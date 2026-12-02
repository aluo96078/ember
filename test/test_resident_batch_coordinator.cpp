#include "resident_batch_coordinator.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>

using namespace dflash::common;

static int passed = 0;
static int failed = 0;

#define CHECK(expr) do { \
    if (expr) { ++passed; } \
    else { ++failed; std::fprintf(stderr, "FAIL %s:%d: %s\n", \
                                  __FILE__, __LINE__, #expr); } \
} while (0)

struct FakeResidentBackend : ResidentBatchBackend {
    struct Session {
        GenerateRequest request;
        DaemonIO io;
        int prefilled = 0;
        int generated = 0;
        bool ready = false;
        bool terminal = false;
        bool cancelled = false;
        bool failed = false;
        bool inline_snapshot_saved = false;
        int  snapshot_saves = 0;
    };

    std::unordered_map<ContinuousBatchSessionId, Session> sessions;
    std::vector<int> decode_batch_sizes;
    int destroyed = 0;
    int restore_position = 2;
    bool fail_decode = false;
    bool native_mixed = false;

    bool resident_session_create(
            ContinuousBatchSessionId id,
            const GenerateRequest &request,
            const DaemonIO &io,
            int restore_slot,
            std::string *error) override {
        if (sessions.count(id)) {
            if (error) *error = "duplicate";
            return false;
        }
        Session session;
        session.request = request;
        session.io = io;
        session.prefilled = restore_slot >= 0 ? restore_position : 0;
        if (session.prefilled > (int)request.prompt.size()) {
            if (error) *error = "bad restore";
            return false;
        }
        session.ready =
            session.prefilled == (int)request.prompt.size() &&
            request.n_gen > 0;
        session.terminal = request.n_gen == 0 &&
                           session.prefilled == (int)request.prompt.size();
        sessions.emplace(id, std::move(session));
        return true;
    }

    bool resident_session_destroy(ContinuousBatchSessionId id) override {
        if (sessions.erase(id) != 1) return false;
        ++destroyed;
        return true;
    }

    bool resident_session_cancel(ContinuousBatchSessionId id) override {
        auto it = sessions.find(id);
        if (it == sessions.end() || it->second.terminal ||
            it->second.cancelled || it->second.failed)
            return false;
        it->second.cancelled = true;
        it->second.terminal = true;
        it->second.ready = false;
        return true;
    }

    bool resident_session_decode_ready(
            ContinuousBatchSessionId id) const override {
        auto it = sessions.find(id);
        return it != sessions.end() && it->second.ready;
    }

    SessionStatus resident_session_status(
            ContinuousBatchSessionId id) const override {
        SessionStatus status;
        auto it = sessions.find(id);
        if (it == sessions.end()) {
            status.failed = true;
            return status;
        }
        status.prefilled_tokens = it->second.prefilled;
        status.decode_ready = it->second.ready;
        status.terminal = it->second.terminal;
        status.cancelled = it->second.cancelled;
        status.failed = it->second.failed;
        return status;
    }

    GenerateResult resident_session_result(
            ContinuousBatchSessionId id) const override {
        GenerateResult result;
        auto it = sessions.find(id);
        if (it == sessions.end() || it->second.failed) {
            result.fail(GenerateErrorCode::BackendSpecific);
            return result;
        }
        result.succeed();
        result.tokens.assign((size_t)it->second.generated, 42);
        result.snapshot_saved = it->second.inline_snapshot_saved;
        return result;
    }

    void resident_session_poll_keepalive(
            ContinuousBatchSessionId id) override {
        auto it = sessions.find(id);
        if (it == sessions.end()) return;
        Session &session = it->second;
        if (session.failed || session.cancelled ||
            session.prefilled >= (int)session.request.prompt.size()) {
            return;
        }
        if (!resident_prefill_check_keepalive(session.io)) {
            session.cancelled = true;
        }
    }

    bool resident_session_snapshot(
            ContinuousBatchSessionId id, int slot) override {
        return sessions.count(id) != 0 && slot >= 0;
    }

    ContinuousBatchPrefillCompletion prefill(
            ContinuousBatchSessionId id, int requested) override {
        auto it = sessions.find(id);
        if (it == sessions.end()) return {};
        Session &session = it->second;
        if (!resident_prefill_check_keepalive(session.io)) {
            session.cancelled = true;
            session.terminal = true;
            ContinuousBatchPrefillCompletion cancelled;
            cancelled.cancelled = true;
            return cancelled;
        }
        const int old_pos = session.prefilled;
        const int consumed = std::min(
            requested,
            (int)session.request.prompt.size() - old_pos);
        if (consumed <= 0) return {};
        const bool prev_saved = session.inline_snapshot_saved;
        const int slice_snap_pos = resident_prefill_slice_snap_pos(
            prev_saved, session.request.snap_pos);
        const int slice_snap_slot = resident_prefill_slice_snap_slot(
            prev_saved, session.request.snap_slot);
        session.prefilled += consumed;
        // 模擬 DeepSeek4Backend::do_prefill()（含 snap_pos == kv_offset 等號分支）
        // 且每次呼叫開頭重設 per-call 旗標。
        bool slice_saved = false;
        if (slice_snap_slot >= 0 && slice_snap_pos > 0 &&
            slice_snap_pos >= old_pos && slice_snap_pos <= session.prefilled) {
            slice_saved = true;
            ++session.snapshot_saves;
        }
        session.inline_snapshot_saved = resident_prefill_accumulate_snapshot_saved(
            prev_saved, slice_saved);
        if (!resident_prefill_check_keepalive(session.io)) {
            session.cancelled = true;
        }
        if (session.prefilled == (int)session.request.prompt.size()) {
            if (session.request.n_gen > 0) session.ready = true;
            else session.terminal = true;
        }
        return {true, consumed};
    }

    bool supports_native_mixed() const override { return native_mixed; }

    // 與 DeepSeek4Backend::execute_mixed() 相同的規則：分片入口取消的 prefill
    // 不中止同批 decode。
    ContinuousBatchMixedCompletion execute_mixed(
            ContinuousBatchSessionId prefill_session, int requested,
            const std::vector<ContinuousBatchSessionId> &decode_ids) override {
        ContinuousBatchMixedCompletion mixed;
        mixed.prefill = prefill(prefill_session, requested);
        if (!mixed.prefill.ok && !mixed.prefill.cancelled) {
            for (ContinuousBatchSessionId id : decode_ids)
                mixed.decode.push_back({id, false, false});
            return mixed;
        }
        mixed.decode = decode_batch(decode_ids);
        return mixed;
    }

    std::vector<ContinuousBatchDecodeCompletion> decode_batch(
            const std::vector<ContinuousBatchSessionId> &ids) override {
        decode_batch_sizes.push_back((int)ids.size());
        std::vector<ContinuousBatchDecodeCompletion> result;
        if (fail_decode) {
            for (ContinuousBatchSessionId id : ids)
                result.push_back({id, false, false});
            return result;
        }
        for (ContinuousBatchSessionId id : ids) {
            auto it = sessions.find(id);
            if (it == sessions.end() || !it->second.ready) {
                result.push_back({id, false, false});
                continue;
            }
            Session &session = it->second;
            session.ready = false;
            ++session.generated;
            session.terminal =
                session.generated >= session.request.n_gen;
            if (!session.terminal) session.ready = true;
            result.push_back({id, true, session.terminal});
        }
        return result;
    }
};

static GenerateRequest request(int prompt_tokens, int generated_tokens) {
    GenerateRequest req;
    req.prompt.resize((size_t)prompt_tokens, 7);
    req.n_gen = generated_tokens;
    return req;
}

int main() {
    {
        FakeResidentBackend backend;
        ResidentBatchCoordinator coordinator(
            backend, ContinuousBatchConfig{3, 4, 2, 0});
        std::string error;
        auto a = coordinator.admit(request(0, 3), {}, -1, 0, &error);
        auto b = coordinator.admit(request(0, 2), {}, -1, 0, &error);
        auto c = coordinator.admit(request(0, 1), {}, -1, 0, &error);
        CHECK(a.has_value());
        CHECK(b.has_value());
        CHECK(c.has_value());
        CHECK(!coordinator.admit(request(1, 1), {}, -1, 0, &error));

        for (int i = 0; i < 30 &&
                        (!coordinator.terminal(*a) ||
                         !coordinator.terminal(*b) ||
                         !coordinator.terminal(*c)); ++i) {
            coordinator.pump(i);
        }
        CHECK(coordinator.terminal(*a));
        CHECK(coordinator.terminal(*b));
        CHECK(coordinator.terminal(*c));
        CHECK(coordinator.result(*a)->tokens.size() == 3);
        CHECK(coordinator.result(*b)->tokens.size() == 2);
        CHECK(coordinator.result(*c)->tokens.size() == 1);
        CHECK(std::find(backend.decode_batch_sizes.begin(),
                        backend.decode_batch_sizes.end(), 3) !=
              backend.decode_batch_sizes.end());
        CHECK(coordinator.release(*a));
        CHECK(coordinator.release(*b));
        CHECK(coordinator.release(*c));
        CHECK(backend.destroyed == 3);
    }

    {
        FakeResidentBackend backend;
        ResidentBatchCoordinator coordinator(
            backend, ContinuousBatchConfig{2, 4, 2, 0});
        std::string error;
        auto restored = coordinator.admit(
            request(5, 1), {}, 4, backend.restore_position, &error);
        CHECK(restored.has_value());
        CHECK(backend.sessions[*restored].prefilled == 2);
        coordinator.pump(0);
        CHECK(backend.sessions[*restored].prefilled == 5);
        coordinator.pump(1);
        CHECK(coordinator.terminal(*restored));
    }

    {
        FakeResidentBackend backend;
        ResidentBatchCoordinator coordinator(
            backend, ContinuousBatchConfig{1, 4, 2, 0});
        std::string error;
        CHECK(!coordinator.admit(request(1, 1), {}, -1, 2, &error));
        CHECK(!error.empty());
        auto id = coordinator.admit(request(0, 3), {}, -1, 0, &error);
        CHECK(id.has_value());
        CHECK(coordinator.cancel(*id));
        CHECK(backend.sessions[*id].cancelled);
        CHECK(coordinator.terminal(*id));
        CHECK(coordinator.release(*id));
    }

    {
        FakeResidentBackend backend;
        backend.fail_decode = true;
        ResidentBatchCoordinator coordinator(
            backend, ContinuousBatchConfig{1, 4, 2, 0});
        std::string error;
        auto id = coordinator.admit(request(0, 1), {}, -1, 0, &error);
        CHECK(id.has_value());
        coordinator.pump(0);
        CHECK(coordinator.terminal(*id));
        auto failed_result = coordinator.result(*id);
        CHECK(failed_result.has_value() && !failed_result->ok());
        CHECK(failed_result &&
              failed_result->error_code() == "backend_specific");
    }

    {
        // 驗證多片 resident prefill：
        // 1) 錨點 snap_pos=4 恰好落在第一片與第二片交界，第二片不重複存檔且保留旗標；
        // 2) 第二片結束後由 on_prefill_keepalive callback 偵測客戶端離線並取消
        //    （不等待 4 秒片內計時、也不手動呼叫 coordinator.cancel），最終仍回報
        //    ok=true 且 snapshot_saved=true，且不會執行第三片 prefill。
        FakeResidentBackend backend;
        ResidentBatchCoordinator coordinator(
            backend, ContinuousBatchConfig{1, 4, 2, 0});
        std::string error;
        GenerateRequest req = request(12, 2);
        req.snap_pos = 4;  // 恰好等於 slice 1 結束 / slice 2 起點（kv_offset）
        req.snap_slot = 1;
        int keepalive_calls = 0;
        bool disconnect_now = false;
        DaemonIO io;
        io.on_prefill_keepalive = [&]() -> bool {
            ++keepalive_calls;
            return !disconnect_now;
        };
        auto id = coordinator.admit(req, io, -1, 0, &error);
        CHECK(id.has_value());
        coordinator.pump(0);  // slice 1: [0, 4) -> hits snap_pos=4 -> saved
        CHECK(backend.sessions[*id].prefilled == 4);
        CHECK(backend.sessions[*id].inline_snapshot_saved);
        CHECK(backend.sessions[*id].snapshot_saves == 1);
        CHECK(keepalive_calls >= 1);
        CHECK(!coordinator.terminal(*id));
        coordinator.pump(1);  // slice 2: [4, 8) -> old_pos==snap_pos, must not re-save
        CHECK(backend.sessions[*id].prefilled == 8);
        CHECK(backend.sessions[*id].inline_snapshot_saved);
        CHECK(backend.sessions[*id].snapshot_saves == 1);
        CHECK(!coordinator.terminal(*id));
        disconnect_now = true;
        coordinator.pump(2);  // slice 3 boundary detects disconnect before prefilling [8, 12)
        CHECK(backend.sessions[*id].prefilled == 8);
        CHECK(backend.sessions[*id].cancelled);
        CHECK(coordinator.terminal(*id));
        CHECK(coordinator.scheduler().session(*id).has_value() &&
              coordinator.scheduler().session(*id)->state ==
                  ContinuousBatchSessionState::Cancelled);
        CHECK(coordinator.scheduler().stats().failures == 0);
        auto res = coordinator.result(*id);
        CHECK(res.has_value() && res->ok() && res->snapshot_saved);
        CHECK(coordinator.release(*id));
    }

    for (bool native : {false, true}) {
        // 已派發後才在分片入口偵測到斷線（排程前輪詢成功、入口輪詢失敗）：
        // 只有斷線的 session 變成 Cancelled，已存快照仍有效；同批另一個
        // session 繼續 decode 到完成，排程器不記任何 failure。
        FakeResidentBackend backend;
        backend.native_mixed = native;
        ResidentBatchCoordinator coordinator(
            backend, ContinuousBatchConfig{2, 4, 4, 0});
        std::string error;
        auto other = coordinator.admit(request(0, 4), {}, -1, 0, &error);
        CHECK(other.has_value());
        GenerateRequest req = request(12, 2);
        req.snap_pos = 4;
        req.snap_slot = 1;
        int keepalive_calls = 0;
        int fail_from_call = -1;
        DaemonIO io;
        io.on_prefill_keepalive = [&]() -> bool {
            ++keepalive_calls;
            return fail_from_call < 0 || keepalive_calls < fail_from_call;
        };
        auto victim = coordinator.admit(req, io, -1, 0, &error);
        CHECK(victim.has_value());

        coordinator.pump(0);  // mixed: victim [0, 4) saves snapshot; other decodes
        CHECK(backend.sessions[*victim].prefilled == 4);
        CHECK(backend.sessions[*victim].inline_snapshot_saved);
        CHECK(backend.sessions[*other].generated == 1);

        // 下一次 pump：reconcile 的排程前輪詢（第 1 次）成功，
        // prefill 入口輪詢（第 2 次）失敗。
        fail_from_call = keepalive_calls + 2;
        const int generated_before = backend.sessions[*other].generated;
        coordinator.pump(1);
        CHECK(backend.sessions[*victim].prefilled == 4);
        CHECK(backend.sessions[*victim].cancelled);
        CHECK(backend.sessions[*other].generated == generated_before + 1);
        CHECK(coordinator.scheduler().session(*victim).has_value() &&
              coordinator.scheduler().session(*victim)->state ==
                  ContinuousBatchSessionState::Cancelled);

        for (int i = 2; i < 20 && !coordinator.terminal(*other); ++i)
            coordinator.pump(i);
        CHECK(coordinator.terminal(*other));
        CHECK(coordinator.scheduler().session(*other)->state ==
              ContinuousBatchSessionState::Finished);
        auto other_res = coordinator.result(*other);
        CHECK(other_res.has_value() && other_res->ok() &&
              other_res->tokens.size() == 4);
        auto victim_res = coordinator.result(*victim);
        CHECK(victim_res.has_value() && victim_res->ok() &&
              victim_res->snapshot_saved);
        CHECK(coordinator.scheduler().stats().failures == 0);
        CHECK(coordinator.release(*victim));
        CHECK(coordinator.release(*other));
    }

    std::printf("resident batch coordinator tests: %d passed, %d failed\n",
                passed, failed);
    return failed == 0 ? 0 : 1;
}
