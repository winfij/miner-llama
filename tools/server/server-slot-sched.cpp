#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min,
        bool ring_past, bool resume_next) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    res.pos_min_thold = pos_min_thold;

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            // a ring checkpoint (every position from pos_min to pos_max) past the divergence still serves it when its
            // window reaches back far enough: the cells from pos_next on are removed before the batch, and the window
            // before it is the one the prompt had then. A default one holds only the last n_swa positions, whatever
            // pos_min says
            if (cur.pos_max > res.pos_next && !(ring_past && cur.ring)) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    // a sliding-window checkpoint holds every position up to pos_max with its window: with resume_next the prompt
    // resumes right after it, as the batch after the checkpoint did when it was taken (so a GPU rounds that batch the
    // same way); upstream resumes at pos_max, which a recurrent state needs
    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max + (resume_next ? 1 : 0)));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto * list : { &states, &held }) {
        for (const auto & state : *list) {
            res += state.size();
        }
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto * list : { &states, &held }) {
        for (const auto & state : *list) {
            res += state.prompt.n_tokens();
        }
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache, the held entry (#47) included
    for (const auto * list : { &states, &held }) {
        for (auto it = list->begin(); it != list->end(); ++it) {
            const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

            if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
                SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
                return nullptr;
            }
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // #47: a held entry stays, so the new one must fit beside it; refused before anything is dropped for it
    if (limit_size > 0 && !held.empty()) {
        size_t size_held = 0;
        for (const auto & state : held) {
            size_held += state.size();
        }
        if (size_held + state_size_new > limit_size) {
            SRV_WRN(" - prompt state size %.3f MiB does not fit beside the held entry (%.3f MiB, limit %.3f MiB), skipping\n",
                    state_size_new / (1024.0 * 1024.0), size_held / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
            return nullptr;
        }
    }

    // #47, token limit, only without a byte limit (--cache-ram -1: limit_size 0, the bound is limit_tokens, n_ctx):
    // update() pops from states only, so held + new tokens above it would pop the new entry itself after the copy.
    // With a byte limit the guard above already bounds held + new, and the bytes are the real limit (update() raises
    // the token bound to limit_size / size_per_token), so a token check here would only refuse what fits
    if (limit_size == 0 && limit_tokens > 0 && !held.empty()) {
        size_t n_held = 0;
        for (const auto & state : held) {
            n_held += state.prompt.n_tokens();
        }

        if (n_held + prompt.n_tokens() > limit_tokens) {
            SRV_WRN(" - prompt of %d tokens does not fit beside the held entry (%zu tokens, token limit %zu), skipping\n",
                    (int) prompt.n_tokens(), n_held, limit_tokens);
            return nullptr;
        }
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ server_prompt_checkpoints_copy(prompt.checkpoints, share_checkpoints),
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

server_prompt_cache_pos server_prompt_cache::find(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp_best) {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp_best = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp_best) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp_best) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    server_prompt_cache_pos res;

    // find the most similar cached prompt, that would also preserve the most context; the held entry (#47) first
    for (auto * list : { &held, &states }) {
        for (auto it = list->begin(); it != list->end(); ++it) {
            if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
                SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
                continue;
            }

            const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

            const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
            const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

            SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f%s\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur,
                    list == &held ? " (held)" : "");

            // don't trash large prompts
            if (f_keep_cur < 0.25f) {
                continue;
            }

            if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
                f_keep_best = f_keep_cur;
                f_sim_best  = f_sim_cur;
                lcp_best    = lcp_cur;

                res = { list, it };
            }
        }
    }

    if (res.list != nullptr) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return res;
}

void server_prompt_cache::take(server_prompt_cache_pos pos, server_prompt & prompt) {
    prompt = std::move(pos.it->prompt);
    pos.list->erase(pos.it);
}

void server_prompt_cache::hold(server_prompt_cache_states::iterator it) {
    held.splice(held.end(), states, it);
}

size_t server_prompt_cache::unhold() {
    const size_t res = held.size();

    states.splice(states.begin(), held);

    return res;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const server_prompt_cache_pos best = find(prompt, tokens_new, lora_new, lcp_best);

    if (best.list != nullptr) {
        {
            auto & data = best.it->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                // #47: the data is intact; held, the saves that make room for a retry cannot drop it
                if (best.list == &states) {
                    hold(best.it);
                }

                return false;
            }

            data.clear();
            data.shrink_to_fit();
        }

        {
            auto & data = best.it->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    // the main state's data is already gone, the entry cannot serve a retry
                    best.list->erase(best.it);

                    return false;
                }

                data.clear();
                data.shrink_to_fit();
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) best.it->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        take(best, prompt);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

int32_t server_slot_pick_extend_parse(const char * env) {
    if (env == nullptr || *env == '\0') {
        return 0;
    }

    char * end = nullptr;
    const long n = strtol(env, &end, 10);

    // not a whole number, or not positive: off
    if (end == env || *end != '\0' || n <= 0) {
        return 0;
    }

    return (int32_t) std::min<long>(n, SLOT_PICK_EXTEND_MAX);
}

int32_t server_slot_pick_extend_env() {
    static const int32_t n = server_slot_pick_extend_parse(getenv("LLAMA_SLOT_PICK_EXTEND"));
    return n;
}

// #102 review: a slot whose LCP with the task runs at least this many tokens past the task's LCP with every other
// non-empty slot is taken to hold the task's own conversation (a retry, an edit, an aborted turn). Two different
// conversations share the system prompt plus the template's few user-header tokens, so their LCPs tie or nearly tie.
// Re-review M-1: this is a heuristic, not proof. It finds the slot that shares the most with the task, which is not
// always the task's conversation: sibling subagents whose prompts share more than the parent's (an agent-type system
// prompt, long common first messages) lead each other's slot by more than this. So a wrong "own" must stay cheap: the
// own branch below always saves the slot it takes (a true retry pays one RAM save), so a wrong pick never overwrites
// another conversation unsaved, and the similarity pass never relies on it
static constexpr size_t PICK_OWN_LEAD = 16;

// the longest LCP of the task with a non-empty slot other than `except`; -1 when there is none: the shared prefix is
// then unknown. Re-review L-4: a busy slot counts on purpose; skipping it would lower the shared-prefix estimate and
// let a stranger's idle slot look like the task's own
static int64_t lcp_others(const std::vector<server_slot_info> & slots, const server_task & task, const server_slot_info * except) {
    int64_t res = -1;

    for (const auto & slot : slots) {
        if (&slot == except || slot.prompt->tokens.empty()) {
            continue;
        }

        res = std::max(res, (int64_t) slot.prompt->tokens.get_common_prefix(task.tokens));
    }

    return res;
}

static bool is_own_slot(const std::vector<server_slot_info> & slots, const server_task & task, const server_slot_info * slot, size_t lcp_len) {
    const int64_t lcp_other = lcp_others(slots, task, slot);

    return lcp_other >= 0 && (int64_t) lcp_len >= lcp_other + (int64_t) PICK_OWN_LEAD;
}

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // #102: with a shared system prompt the similarity pass sends every conversation to one slot and LRU moves a
    // conversation's back-to-back turns to the other slot (rig 2026-11-22, session.txt:343-344). With the switch on,
    // the slot the task extends goes first, then the task's own slot when it is a retry (review H1), then an empty
    // slot (the LRU pick below sorts empty slots first)
    const bool pick_ext = pick_extend > 0 && task.id_slot == -1;

    bool skip_sim = false;

    if (pick_ext) {
        // #102 review M2: the tolerance covers the reply's last sampled token (end of turn), which the slot never
        // caches; clamped so that another conversation's slot is never counted as extended and overwritten unsaved
        const size_t n_tail = std::min(pick_extend, SLOT_PICK_EXTEND_MAX);

        size_t lcp_best = 0;

        // the idle slot with the longest LCP that the task does not extend (an equal LCP: the older slot)
        const server_slot_info * near = nullptr;
        size_t lcp_near = 0;

        bool has_empty = false;

        // TODO #112 review M2 (2026-11-24): a slot launched in this pass (a release requeues every deferred task, so
        // the next one is picked right after) still holds its previous task's cells, cut to its task's LCP only when
        // the slot is next processed. Cells that its task's prompt does not extend are such stale cells: neither the
        // busy hold nor the busy size reads them (u1 U-S4f, U-S17s; e2e S4b took the main's slot beside them)
        const auto busy_stale = [](const server_slot_info & s) {
            const auto & cells = s.prompt->tokens;
            return s.task != nullptr && cells.get_common_prefix(s.task->tokens) < std::min(cells.size(), s.task->tokens.size());
        };

        // TODO #112 S17 (2026-11-23): the longest LCP of the task with a busy slot, its cells or its task's prompt
        size_t lcp_busy = 0;

        for (const auto & slot : slots) {
            const auto & tokens = slot.prompt->tokens;

            if (slot.is_processing) {
                if (!busy_stale(slot)) {
                    lcp_busy = std::max(lcp_busy, tokens.get_common_prefix(task.tokens));
                }
                if (slot.task != nullptr) {
                    lcp_busy = std::max(lcp_busy, slot.task->tokens.get_common_prefix(task.tokens));
                }
                continue;
            }

            // an empty slot loses nothing to a lora change, so it counts as empty whatever its lora config
            if (tokens.empty()) {
                has_empty = true;
                continue;
            }

            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                continue;
            }

            const size_t lcp_len = tokens.get_common_prefix(task.tokens);

            SLT_TRC(slot, "pick extend: lcp = %zu of %zu cached, task %zu\n", lcp_len, tokens.size(), task.tokens.size());

            if (lcp_len + n_tail >= tokens.size()) {
                if (lcp_len > lcp_best) {
                    lcp_best = lcp_len;

                    ret = &slot;
                }
            } else if (lcp_len > lcp_near || (near != nullptr && lcp_len == lcp_near && slot.t_last_used < near->t_last_used)) {
                lcp_near = lcp_len;

                near = &slot;
            }
        }

        // TODO #112 ext guard (2026-11-23): an extension of a small slot must not beat a larger LCP on another idle
        // slot (e2e S16: ext 23/23/360 against 355 on main's slot); the task then picks as if nothing were extended
        if (ret != nullptr && lcp_best < lcp_near) {
            ret = nullptr;
        }

        // TODO #112 S17 (2026-11-23), the busy hold: a busy slot that shares more with the task than the chosen idle
        // slot holds (a concurrent continuation of the main conversation, real traffic 2026-11-23 20:21) wins once
        // released, so the task waits for it instead of re-reading the shared prefix beside it. Not on the
        // empty-slot pick: after the release the task would still go to the empty slot (Re-review L-1), the known
        // limit beside S8b. The deferral is logged here in select(), not in the lambda: the rig's pick extraction
        // greps "select:", and a line logged from a lambda is prefixed "operator ():"
        const auto held_for_busy = [&](const server_slot_info & s) {
            return lcp_busy > s.prompt->tokens.size();
        };

        // each deferral line ends with the held task's id (the line's "task" field is the slot's, review L6)
        if (ret != nullptr && held_for_busy(*ret)) {
            SLT_INF(*ret, "deferred: busy shares %zu, slot has %zu, task %d\n", lcp_busy, ret->prompt->tokens.size(), task.id);

            return {};
        }

        // the one INF line per pick, kept short for the rig log, which wraps at ~98 characters: lcp/cached/task
        if (ret != nullptr) {
            SLT_INF(*ret, "selected slot by ext %zu/%zu/%zu\n", lcp_best, ret->prompt->tokens.size(), task.tokens.size());

            return { ret->id, false };
        }

        if (has_empty) {
            // #102 review H1: a retry, an edit or an aborted turn extends no slot, but its LCP runs past the shared
            // prefix on its own slot; an empty slot would re-read it in full and split the conversation. It stays,
            // and its slot is always saved (a stateless task excepted), as in the similarity pass. With no other
            // non-empty slot the shared prefix is unknown, a new conversation looks the same, and the empty slot wins.
            // Re-review L-1: so this cannot fire at -np 2: the other slot is the empty one, no other non-empty slot
            // exists, and the pick falls to the similarity pass, i.e. the accepted limit
            if (near != nullptr && is_own_slot(slots, task, near, lcp_near)) {
                if (held_for_busy(*near)) {
                    SLT_INF(*near, "deferred: busy shares %zu, slot has %zu, task %d\n", lcp_busy, near->prompt->tokens.size(), task.id);

                    return {};
                }

                ret = near;

                SLT_INF(*ret, "selected slot by own %zu/%zu/%zu\n", lcp_near, ret->prompt->tokens.size(), task.tokens.size());

                update_cache = !task.is_stateless();

                return { ret->id, update_cache };
            }

            skip_sim = true;
        } else {
            // TODO #112 (2026-11-23), C4 plus a release-driven hold. With no extended and no empty slot the similarity
            // pass and LRU below weigh only the LCP fraction and age, never what the overwritten slot loses: a review
            // under -sps, or one arriving while the other review was busy, took the main's slot (u1 U-S3, U-S4, U-S7,
            // U-S9). Here: the best f_sim over -sps (ties: the smaller loss, then the older slot), else the longest
            // LCP (ties: the older slot); a slot with another lora config counts as LCP 0. If a slot is busy and the
            // pick would lose more than the smallest busy slot holds, the task is deferred: the caller defers on -1
            // and each release requeues every deferred task (review M2). Accepted limit (U-S6): two live
            // conversations sharing a system prompt are told apart only by LCP
            const server_slot_info * best = nullptr;
            size_t lcp_c = 0;
            bool   sim_c = false;

            bool   any_busy = false;
            size_t busy_min = 0;

            for (const auto & slot : slots) {
                if (slot.is_processing) {
                    const size_t n_busy = busy_stale(slot) ? (size_t) slot.task->n_tokens() :
                        (size_t) std::max(slot.prompt->n_tokens(), slot.task ? (int) slot.task->n_tokens() : 0);

                    busy_min = any_busy ? std::min(busy_min, n_busy) : n_busy;
                    any_busy = true;
                    continue;
                }

                const size_t lcp_s = lora_should_clear_cache(slot.prompt->lora, lora) ? 0 : slot.prompt->tokens.get_common_prefix(task.tokens);
                const bool   sim_s = slot_prompt_similarity != 0.0f && float(lcp_s) / task.tokens.size() > slot_prompt_similarity;
                const size_t n_s   = slot.prompt->tokens.size();

                bool better;
                if (best == nullptr) {
                    better = true;
                } else if (sim_s != sim_c) {
                    better = sim_s;
                } else if (lcp_s != lcp_c) {
                    better = lcp_s > lcp_c;
                } else if (sim_s && n_s != best->prompt->tokens.size()) {
                    better = n_s < best->prompt->tokens.size(); // equal LCP: the smaller loss
                } else {
                    better = slot.t_last_used < best->t_last_used;
                }

                if (better) {
                    best  = &slot;
                    lcp_c = lcp_s;
                    sim_c = sim_s;
                }
            }

            if (best == nullptr) {
                return {};
            }

            if (held_for_busy(*best)) {
                SLT_INF(*best, "deferred: busy shares %zu, slot has %zu, task %d\n", lcp_busy, best->prompt->tokens.size(), task.id);

                return {};
            }

            const size_t n_best = best->prompt->tokens.size();

            if (any_busy && n_best - lcp_c > busy_min) {
                SLT_INF(*best, "deferred: would lose %zu, busy %zu, task %d\n", n_best - lcp_c, busy_min, task.id);

                return {};
            }

            if (sim_c) {
                SLT_INF(*best, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        float(lcp_c) / task.tokens.size(), slot_prompt_similarity, float(lcp_c) / n_best);
            } else {
                SLT_INF(*best, "selected slot by LCP %zu/%zu/%zu\n", lcp_c, n_best, task.tokens.size());
            }

            return { best->id, !task.is_stateless() };
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f && !skip_sim) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // #102: with the switch on an equal LCP goes to the older slot, so a new conversation does not evict the
            // conversation on the lowest slot id (the parent) every time
            const bool older_tie = pick_ext && ret != nullptr && f_sim_cur == f_sim_best && slot.t_last_used < ret->t_last_used;

            // select the current slot if the criteria match
            if ((f_sim_cur > f_sim_best || older_tie) && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            const float f_keep = (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size();

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            // #102: with the switch on the task does not extend this slot, so the slot is saved whatever f_keep (the
            // rig's early re-reads were unsaved overwrites at f_keep ~0.67, where the shared system prompt alone keeps
            // more than half). Re-review M-1: no "own conversation" exemption here, is_own_slot is a heuristic that
            // sibling subagents defeat; a true retry costs one RAM save instead
            if (f_keep < 0.5f || pick_ext) {
                update_cache = true;
            }
        }
    }

    // #43: a slot requested by id that is empty (e.g. evicted to the prompt cache) looks in the cache too; the
    // similarity pass above skips empty slots, which left f_keep at 0/0 and update_cache false (measured 2026-11-21:
    // an evicted 50k conversation was read again instead of restored)
    if (ret != nullptr && ret->prompt->tokens.empty()) {
        update_cache = true;
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    update_cache = update_cache && !task.is_stateless();

    return { ret->id, update_cache };
}
