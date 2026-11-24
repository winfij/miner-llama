#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_prefix_hashes(testing & t) {
    const size_t n_blk = server_tokens::hash_block_size;

    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(3 * n_blk + 10), false);
        t.assert_equal("full blocks only", (size_t) 3, a.get_prefix_hashes().size());
        t.assert_equal("same tokens", 3 * n_blk, a.get_common_prefix_lower(a.clone().get_prefix_hashes()));
        t.assert_equal("no hashes",   (size_t) 0, a.get_common_prefix_lower({}));

        // the exact value is 2 * n_blk + 5
        llama_tokens toks = make_tokens(3 * n_blk + 10);
        toks[2 * n_blk + 5] = 7;
        server_tokens b(toks, false);
        t.assert_equal("diverge in block 2", 2 * n_blk, a.get_common_prefix_lower(b.get_prefix_hashes()));
        t.assert_equal("exact, diverge in block 2", 2 * n_blk + 5, a.get_common_prefix(b));
        t.assert_equal("exact, same tokens",        3 * n_blk + 10, a.get_common_prefix(a.clone()));
        t.assert_equal("b is shorter",       1 * n_blk, a.get_common_prefix_lower(server_tokens(make_tokens(n_blk + 3), false).get_prefix_hashes()));

        toks[0] = 7;
        t.assert_equal("diverge in block 0", (size_t) 0, a.get_common_prefix_lower(server_tokens(toks, false).get_prefix_hashes()));
    }

    {
        server_tokens a(make_tokens(3 * n_blk), false);
        const auto hashes = a.get_prefix_hashes();

        server_tokens b = a.clone();
        b.set_token(n_blk + 1, 7);
        t.assert_equal("set_token", n_blk, b.get_common_prefix_lower(hashes));

        b = a.clone();
        b.keep_first(n_blk + 1);
        for (size_t i = n_blk + 1; i < 3 * n_blk; i++) {
            b.push_back(7);
        }
        t.assert_equal("keep_first + push_back", n_blk, b.get_common_prefix_lower(hashes));

        b.clear();
        t.assert_equal("clear", (size_t) 0, b.get_prefix_hashes().size());
    }

    {
        // the image chunk starts in block 0 and ends in a later block
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = n_blk - 4;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image is longer than a block", n_image > n_blk);
        t.assert_equal("exact value", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("block ends inside the image", i_image, a.get_common_prefix_lower(make_mtmd(true, 2).get_prefix_hashes()));
        t.assert_equal("text in place of the image",  (size_t) 0, a.get_common_prefix_lower(make_mtmd(false, 1).get_prefix_hashes()));
    }
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("prefix_hashes", test_server_tokens_prefix_hashes);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

// #47: the entry a failed load() found is held out of `states`, so the saves that make room for the retry cannot drop it
static void test_server_prompt_cache_hold(testing & t) {
    // 8 tokens from base: prompts from different bases share no prefix
    auto make_prompt = [](llama_token base) {
        llama_tokens toks;
        for (llama_token i = 0; i < 8; i++) {
            toks.push_back(base + i);
        }
        server_prompt res;
        res.tokens = server_tokens(toks, false);
        return res;
    };
    auto first_token = [](const server_prompt_cache_state & s) {
        return s.prompt.tokens[0];
    };
    // the new prompt: the 8 tokens of base and 4 more
    auto make_tokens = [](llama_token base) {
        llama_tokens toks;
        for (llama_token i = 0; i < 12; i++) {
            toks.push_back(base + i);
        }
        return server_tokens(toks, false);
    };

    server_prompt_cache cache(0, 0);
    cache.limit_size = 3000; // bytes, three entries of 1000

    t.assert_true("alloc A", cache.alloc(make_prompt(100), 1000, 0) != nullptr);
    t.assert_true("alloc B", cache.alloc(make_prompt(200), 1000, 0) != nullptr);
    t.assert_true("alloc C", cache.alloc(make_prompt(300), 1000, 0) != nullptr);

    // A, the oldest, is the one a failed restore found
    cache.hold(cache.states.begin());
    t.assert_equal("held: one entry", (size_t) 1, cache.held.size());
    t.assert_equal("held: out of states", (size_t) 2, cache.states.size());
    t.assert_equal("held bytes count against the limit", (size_t) 3000, cache.size());

    // a save that makes room pops B, the oldest entry still in states, not A
    t.assert_true("alloc D", cache.alloc(make_prompt(400), 1000, 0) != nullptr);
    t.assert_true("A survives the alloc", !cache.held.empty() && first_token(cache.held.front()) == 100);
    t.assert_true("B made room", !cache.states.empty() && first_token(cache.states.front()) == 300);

    // a save that would fit only by dropping A is refused, and leaves A held
    t.assert_true("alloc of 2500 refused", cache.alloc(make_prompt(500), 2500, 0) == nullptr);
    t.assert_equal("A still held", (size_t) 1, cache.held.size());
    t.assert_equal("the refusal drops nothing", (size_t) 2, cache.states.size());
    t.assert_true("size within the limit", cache.size() <= cache.limit_size);

    // update() trims states only
    cache.limit_size = 1500;
    cache.update();
    t.assert_equal("update: A still held", (size_t) 1, cache.held.size());
    t.assert_true("update: C and D drained, the held entry alone fits", cache.states.empty());

    // the retry's search finds the held entry
    {
        server_prompt empty;
        int lcp = 0;
        auto pos = cache.find(empty, make_tokens(100), {}, lcp);
        t.assert_true("find: the held entry", pos.list == &cache.held && pos.it == cache.held.begin());
        t.assert_equal("find: lcp", 8, lcp);
    }

    // not consumed: unhold puts A back at the front of states, the oldest position
    t.assert_equal("unhold: one entry back", (size_t) 1, cache.unhold());
    t.assert_true("unhold: held empty", cache.held.empty());
    t.assert_true("unhold: A at the front", !cache.states.empty() && first_token(cache.states.front()) == 100);

    // consumed: the retry took A, unhold puts nothing back
    cache.limit_size = 0;
    cache.hold(cache.states.begin());
    {
        server_prompt prompt;
        int lcp = 0;
        auto pos = cache.find(prompt, make_tokens(100), {}, lcp);
        t.assert_true("find again: the held entry", pos.list == &cache.held);
        if (pos.list != nullptr) {
            cache.take(pos, prompt);
        }
        t.assert_true("take: the prompt moved out", prompt.n_tokens() == 8 && prompt.tokens[0] == 100);
    }
    t.assert_equal("unhold after take: nothing back", (size_t) 0, cache.unhold());
    bool has_a = false;
    for (const auto & s : cache.states) {
        has_a = has_a || first_token(s) == 100;
    }
    t.assert_true("consumed A is not in states", !has_a);

    // no byte limit (--cache-ram -1), a token limit: held tokens count against it, update() would pop the new save
    {
        server_prompt_cache tc(-1, 20);
        t.assert_true("tokens: alloc A", tc.alloc(make_prompt(100), 1000, 0) != nullptr);
        t.assert_true("tokens: alloc B", tc.alloc(make_prompt(200), 1000, 0) != nullptr);
        tc.hold(tc.states.begin());

        // 8 held + 14 new > 20: refused before B is dropped or anything is copied
        llama_tokens big;
        for (llama_token i = 0; i < 14; i++) {
            big.push_back(300 + i);
        }
        server_prompt big_prompt;
        big_prompt.tokens = server_tokens(big, false);
        t.assert_true("tokens: too large beside the held entry, refused", tc.alloc(big_prompt, 1000, 0) == nullptr);
        t.assert_equal("tokens: the refusal drops nothing", (size_t) 1, tc.states.size());
        t.assert_equal("tokens: A still held", (size_t) 1, tc.held.size());

        // a save that fits beside the held entry is still taken
        t.assert_true("tokens: alloc C fits", tc.alloc(make_prompt(400), 1000, 0) != nullptr);

        // update() pops B (8 + 8 + 8 > 20), never the held A or the new C
        tc.update();
        t.assert_equal("tokens: update, A still held", (size_t) 1, tc.held.size());
        t.assert_equal("tokens: update, only C left in states", (size_t) 1, tc.states.size());
        t.assert_true("tokens: update, C in states", !tc.states.empty() && first_token(tc.states.front()) == 400);

        // a prompt fully contained in the held entry is not saved twice
        llama_tokens part;
        for (llama_token i = 0; i < 4; i++) {
            part.push_back(100 + i);
        }
        server_prompt part_prompt;
        part_prompt.tokens = server_tokens(part, false);
        t.assert_true("held: contained prompt not saved again", tc.alloc(part_prompt, 1000, 0) == nullptr);
    }

    // a byte limit: the byte guard bounds held + new, and the token limit (n_ctx in production) must not refuse
    // what fits in bytes; 500 bytes per token, so the byte limit allows only 20 tokens, as limit_tokens does
    {
        server_prompt_cache bc(0, 20);
        bc.limit_size = 10000; // bytes
        t.assert_true("bytes: alloc A", bc.alloc(make_prompt(100), 4000, 0) != nullptr);
        t.assert_true("bytes: alloc B", bc.alloc(make_prompt(200), 4000, 0) != nullptr);
        bc.hold(bc.states.begin());

        // 8 held + 14 new > 20 tokens, but 4000 + 4000 <= 10000 bytes: accepted, B makes room
        llama_tokens big;
        for (llama_token i = 0; i < 14; i++) {
            big.push_back(300 + i);
        }
        server_prompt big_prompt;
        big_prompt.tokens = server_tokens(big, false);
        t.assert_true("bytes: fits in bytes beside the held entry, accepted", bc.alloc(big_prompt, 4000, 0) != nullptr);
        t.assert_equal("bytes: A still held", (size_t) 1, bc.held.size());
    }
}

// #102: LLAMA_SLOT_PICK_EXTEND, slot selection when conversations share a system prompt
static void test_server_slot_pick_extend(testing & t) {
    // tokens 1..n_sys are the shared system prompt; a conversation's own tokens start at its base
    const int n_sys = 30;
    auto conv = [&](llama_token base, int n_own) {
        llama_tokens toks;
        for (int i = 1; i <= n_sys; i++) {
            toks.push_back(i);
        }
        for (int i = 0; i < n_own; i++) {
            toks.push_back(base + i);
        }
        return toks;
    };
    auto make_prompt = [](const llama_tokens & toks) {
        server_prompt res;
        res.tokens = server_tokens(toks, false);
        return res;
    };
    auto make_task = [](const llama_tokens & toks, server_task_type type = SERVER_TASK_TYPE_COMPLETION) {
        server_task task(type);
        task.tokens = server_tokens(toks, false);
        return task;
    };
    auto plus = [](llama_tokens toks, int n, llama_token base = 9000) {
        for (int i = 0; i < n; i++) {
            toks.push_back(base + i);
        }
        return toks;
    };
    const std::vector<common_adapter_lora_info> lora;

    const llama_tokens a = conv(1000, 20); // 50 tokens, f_keep 0.6 for a request that shares only the system prompt
    const llama_tokens b = conv(2000, 20);
    const llama_tokens c = conv(3000, 20);

    server_slot_sched off;
    off.slot_prompt_similarity = 0.1f;
    off.pick_extend = 0;

    server_slot_sched on = off;
    on.pick_extend = 1;

    server_prompt p_empty;
    server_prompt p_a = make_prompt(a);
    server_prompt p_b = make_prompt(b);

    // B's first turn, A on slot 0, slot 1 empty
    {
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 10, &p_a },
            { 1, nullptr, false, -1, &p_empty },
        };
        const auto task = make_task(plus(conv(2000, 20), 5));

        const auto plan_off = off.select(slots, task, lora);
        t.assert_equal("off: the shared prefix takes B to A's slot (today)", 0, plan_off.id_slot);

        const auto plan_on = on.select(slots, task, lora);
        t.assert_equal("on: B goes to the empty slot", 1, plan_on.id_slot);
        t.assert_true("on: an empty slot looks in the RAM cache", plan_on.update_cache);
    }

    // A's next turn, A on slot 0 (used last), B on slot 1
    {
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_a },
            { 1, nullptr, false, 10, &p_b },
        };
        const auto task = make_task(plus(a, 40));

        server_slot_sched lru_off = off;
        lru_off.slot_prompt_similarity = 0.0f;
        t.assert_equal("off, -sps 0: a back-to-back turn moves to the LRU slot (today)", 1, lru_off.select(slots, task, lora).id_slot);

        server_slot_sched lru_on = on;
        lru_on.slot_prompt_similarity = 0.0f;
        const auto plan_lru = lru_on.select(slots, task, lora);
        t.assert_equal("on, -sps 0: the extended slot wins over LRU", 0, plan_lru.id_slot);
        t.assert_true("on: an extended slot keeps its state, no save", !plan_lru.update_cache);

        const auto plan_on = on.select(slots, task, lora);
        t.assert_equal("on: A stays on its slot", 0, plan_on.id_slot);
        t.assert_true("on: no save", !plan_on.update_cache);
    }

    // several slots extended: the longest wins
    {
        server_prompt p_short = make_prompt(conv(1000, 5));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_short },
            { 1, nullptr, false, 10, &p_a },
        };
        t.assert_equal("on: the longest extended slot wins", 1, on.select(slots, make_task(plus(a, 10)), lora).id_slot);
    }

    // the tail tolerance: the cached tokens may differ from the request in their last pick_extend tokens
    {
        llama_tokens a_tail1 = a; a_tail1.back() = 7777;
        llama_tokens a_tail2 = a_tail1; a_tail2[a_tail2.size() - 2] = 7778;
        server_prompt p_tail1 = make_prompt(a_tail1);
        server_prompt p_tail2 = make_prompt(a_tail2);
        const auto task = make_task(plus(a, 10));

        const std::vector<server_slot_info> slots1 = {
            { 0, nullptr, false, 10, &p_b },
            { 1, nullptr, false, 20, &p_tail1 },
            { 2, nullptr, false, -1, &p_empty },
        };
        const auto plan1 = on.select(slots1, task, lora);
        t.assert_equal("on: a 1-token tail mismatch still extends", 1, plan1.id_slot);
        t.assert_true("on: tail mismatch: no save", !plan1.update_cache);

        const std::vector<server_slot_info> slots2 = {
            { 0, nullptr, false, 10, &p_b },
            { 1, nullptr, false, 20, &p_tail2 },
            { 2, nullptr, false, -1, &p_empty },
        };
        // review H1: not an extension, but its LCP (48) runs 18 past slot 0's (30): its own slot keeps it
        const auto plan2 = on.select(slots2, task, lora);
        t.assert_equal("on, tolerance 1: a 2-token tail mismatch does not extend, its own slot keeps it", 1, plan2.id_slot);
        t.assert_true("on, tolerance 1: own slot at f_keep 0.96 is saved too (a wrong own must stay cheap)", plan2.update_cache);

        server_slot_sched on2 = on;
        on2.pick_extend = 2;
        t.assert_equal("on, tolerance 2: a 2-token tail mismatch extends", 1, on2.select(slots2, task, lora).id_slot);
    }

    // a third conversation, no slot extended and none empty: equal LCP goes to the least recently used slot, saved
    {
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_a },
            { 1, nullptr, false, 10, &p_b },
        };
        const auto task = make_task(plus(c, 5));

        t.assert_equal("off: an LCP tie goes to the lowest slot id (today)", 0, off.select(slots, task, lora).id_slot);
        t.assert_true("off: f_keep 0.6, not saved (today)", !off.select(slots, task, lora).update_cache);

        const auto plan_on = on.select(slots, task, lora);
        t.assert_equal("on: an LCP tie goes to the older slot", 1, plan_on.id_slot);
        t.assert_true("on: the overwritten slot is saved whatever f_keep", plan_on.update_cache);
    }

    // a retried (truncated) conversation: its own slot keeps the longest prefix, so it stays there
    {
        server_prompt p_a_long = make_prompt(plus(a, 40));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_a_long },
            { 1, nullptr, false, 10, &p_b },
        };
        const auto task = make_task(plus(plus(a, 30), 5, 8000)); // keeps 80 of 90 cached tokens
        const auto plan_on = on.select(slots, task, lora);
        t.assert_equal("on: a retry stays on its own slot (LCP-best)", 0, plan_on.id_slot);
        // re-review M-1: the similarity pass always saves under the switch (the lead test is only a heuristic), so a
        // true retry costs one RAM save; the own branch (an empty slot exists) below saves too
        t.assert_true("on: a retry in the similarity pass is saved (f_keep 0.89)", plan_on.update_cache);

        // review H1: an empty slot must not take the retry away from its own slot (it would re-read it in full)
        const std::vector<server_slot_info> slots_e = {
            { 0, nullptr, false, 20, &p_a_long },
            { 1, nullptr, false, 10, &p_b },
            { 2, nullptr, false, -1, &p_empty },
        };
        const auto plan_e = on.select(slots_e, task, lora);
        t.assert_equal("on, empty slot 2: a retry still stays on its own slot", 0, plan_e.id_slot);
        t.assert_true("on, empty slot 2: a retry on its own slot is saved (one RAM save)", plan_e.update_cache);

        // a new conversation shares only the system prompt with both slots: the empty slot still wins
        t.assert_equal("on, empty slot 2: a new conversation takes the empty slot", 2,
                       on.select(slots_e, make_task(plus(c, 5)), lora).id_slot);
    }

    // re-review M-1: two sibling subagents share more than the parent's prompt (an agent-type system prompt); the lead
    // test calls the sibling's slot "own", but it holds another conversation and must still be saved at f_keep >= 0.5
    {
        const llama_tokens sib_base = conv(500, 20);                        // system prompt + 20 shared tokens
        server_prompt p_sib1 = make_prompt(plus(sib_base, 20, 6000));       // 70 tokens
        server_prompt p_parent = make_prompt(a);
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 10, &p_sib1 },
            { 1, nullptr, false, 20, &p_parent },
        };
        const auto plan = on.select(slots, make_task(plus(plus(sib_base, 20, 6500), 5)), lora); // LCP 50 vs 30, f_keep 0.71
        t.assert_equal("on: a sibling's turn lands on the sibling's slot (LCP-best)", 0, plan.id_slot);
        t.assert_true("on: the sibling's slot is saved at f_keep 0.71 though it leads by 20", plan.update_cache);
    }

    // s4 (review of s3, Medium): -np 3 with one slot empty; sibling 2 leads sibling 1's slot by 20 tokens, so the own
    // branch takes it at f_keep 0.71. It must be saved, or the siblings ping-pong on one slot while a slot idles
    {
        const llama_tokens sib_base = conv(500, 20);
        server_prompt p_sib1 = make_prompt(plus(sib_base, 20, 6000));
        server_prompt p_parent = make_prompt(a);
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 10, &p_sib1 },
            { 1, nullptr, false, 20, &p_parent },
            { 2, nullptr, false, -1, &p_empty },
        };
        const auto plan = on.select(slots, make_task(plus(plus(sib_base, 20, 6500), 5)), lora);
        t.assert_equal("on, empty slot: sibling 2 takes sibling 1's slot through the own branch", 0, plan.id_slot);
        t.assert_true("on, empty slot: the own branch saves the sibling's slot at f_keep 0.71", plan.update_cache);
    }

    // re-review L-3: the own branch of an embedding (stateless) task never saves; a completion at the same LCP does
    {
        server_prompt p_big = make_prompt(conv(1000, 100)); // 130 tokens, the task keeps 50 (f_keep 0.38)
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_big },
            { 1, nullptr, false, 10, &p_b },
            { 2, nullptr, false, -1, &p_empty },
        };
        const llama_tokens toks = plus(conv(1000, 20), 5, 8000);
        const auto plan_c = on.select(slots, make_task(toks), lora);
        t.assert_equal("on: own branch, a completion retry stays on its slot", 0, plan_c.id_slot);
        t.assert_true("on: own branch, a completion retry at f_keep 0.38 is saved", plan_c.update_cache);

        const auto plan_emb = on.select(slots, make_task(toks, SERVER_TASK_TYPE_EMBEDDING), lora);
        t.assert_equal("on: own branch, an embedding retry stays on its slot", 0, plan_emb.id_slot);
        t.assert_true("on: own branch, an embedding retry is not saved", !plan_emb.update_cache);
    }

    // re-review L-3: the lead boundary: 15 tokens past the other slots' LCP is not own, 16 is
    {
        server_prompt p_x = make_prompt(conv(1000, 40));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_x },
            { 1, nullptr, false, 10, &p_b },
            { 2, nullptr, false, -1, &p_empty },
        };
        // slot 1 shares the 30 system tokens: LCP 45 is a lead of 15, LCP 46 a lead of 16
        t.assert_equal("on: a lead of 15 is not own, the empty slot wins", 2,
                       on.select(slots, make_task(plus(conv(1000, 15), 5, 8000)), lora).id_slot);
        t.assert_equal("on: a lead of 16 is own, the slot stays", 0,
                       on.select(slots, make_task(plus(conv(1000, 16), 5, 8000)), lora).id_slot);
    }

    // review M1: a different conversation on the LCP-best slot is still saved at f_keep >= 0.5 (s1's fix): its LCP
    // ties the other slot's, so it does not run past the shared prefix
    {
        server_prompt p_a_short = make_prompt(conv(1000, 5)); // f_keep 30 / 35 = 0.86 for a new conversation
        server_prompt p_b_short = make_prompt(conv(2000, 5));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_a_short },
            { 1, nullptr, false, 10, &p_b_short },
        };
        const auto plan = on.select(slots, make_task(plus(c, 5)), lora);
        t.assert_equal("on: a new short conversation takes the older slot", 1, plan.id_slot);
        t.assert_true("on: another conversation's slot is saved at f_keep 0.86", plan.update_cache);
    }

    // review M2: a large n is clamped, so another conversation's slot is never an "extension"
    {
        server_slot_sched on_big = on;
        on_big.pick_extend = 1000;
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_a },
            { 1, nullptr, false, 10, &p_b },
        };
        const auto plan = on_big.select(slots, make_task(plus(c, 5)), lora);
        t.assert_true("on, n = 1000: a new conversation saves the slot it takes", plan.update_cache);

        // within the clamp: a tail of SLOT_PICK_EXTEND_MAX tokens still extends
        llama_tokens a_tail = a;
        for (int i = 0; i < SLOT_PICK_EXTEND_MAX; i++) {
            a_tail[a_tail.size() - 1 - i] = 7000 + i;
        }
        server_prompt p_tail = make_prompt(a_tail);
        const std::vector<server_slot_info> slots_t = {
            { 0, nullptr, false, 10, &p_b },
            { 1, nullptr, false, 20, &p_tail },
            { 2, nullptr, false, -1, &p_empty },
        };
        const auto plan_t = on_big.select(slots_t, make_task(plus(a, 10)), lora);
        t.assert_equal("on, n = 1000: a tail of the max still extends", 1, plan_t.id_slot);
        t.assert_true("on, n = 1000: the extension does not save", !plan_t.update_cache);
    }

    // review L1: an empty slot with another lora config is still empty, the new conversation takes it
    {
        common_adapter_lora_info other;
        other.scale = 0.0f;
        other.ptr   = reinterpret_cast<llama_adapter_lora *>(0x10); // never dereferenced at scale 0
        server_prompt p_empty_lora;
        p_empty_lora.lora = { other };
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 10, &p_a },
            { 1, nullptr, false, -1, &p_empty_lora },
        };
        t.assert_equal("on: an empty slot with another lora config counts as empty", 1,
                       on.select(slots, make_task(plus(b, 5)), lora).id_slot);
    }

    // busy slots, id_slot pinning and stateless tasks are as today
    {
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, true,  20, &p_a },
            { 1, nullptr, false, 10, &p_b },
            { 2, nullptr, false, -1, &p_empty },
        };
        t.assert_equal("on: a busy extended slot is skipped", 2, on.select(slots, make_task(plus(a, 10)), lora).id_slot);

        const std::vector<server_slot_info> idle = {
            { 0, nullptr, false, 20, &p_a },
            { 1, nullptr, false, 10, &p_b },
        };
        auto pinned = make_task(plus(a, 10));
        pinned.id_slot = 1;
        t.assert_equal("on: id_slot pins the slot", 1, on.select(idle, pinned, lora).id_slot);

        // review M3: rule 3 (no extension, no empty slot) saves for a completion; the same task stateless does not
        t.assert_true("on: rule 3 saves for a completion", on.select(idle, make_task(plus(c, 5)), lora).update_cache);
        const auto plan_emb = on.select(idle, make_task(plus(c, 5), SERVER_TASK_TYPE_EMBEDDING), lora);
        t.assert_true("on: a stateless task never updates the cache", !plan_emb.update_cache);
    }

    // review L5: the member defaults to off, the server sets it from LLAMA_SLOT_PICK_EXTEND
    {
        server_slot_sched def;
        t.assert_equal("pick_extend defaults to 0", 0, def.pick_extend);
    }

    // review L3: LLAMA_SLOT_PICK_EXTEND parsing, clamped to SLOT_PICK_EXTEND_MAX
    {
        t.assert_equal("parse: unset", 0, server_slot_pick_extend_parse(nullptr));
        t.assert_equal("parse: empty", 0, server_slot_pick_extend_parse(""));
        t.assert_equal("parse: 1", 1, server_slot_pick_extend_parse("1"));
        t.assert_equal("parse: the max", SLOT_PICK_EXTEND_MAX, server_slot_pick_extend_parse("8"));
        t.assert_equal("parse: clamped", SLOT_PICK_EXTEND_MAX, server_slot_pick_extend_parse("100"));
        t.assert_equal("parse: negative is off", 0, server_slot_pick_extend_parse("-2"));
        t.assert_equal("parse: not a number is off", 0, server_slot_pick_extend_parse("abc"));
        t.assert_equal("parse: trailing junk is off", 0, server_slot_pick_extend_parse("2x"));
    }
}

// TODO #112 (slot-pick-robust): scenarios of the select() pick under OpenCode-shaped traffic. Each asserts the CORRECT
// pick (the live main conversation is never overwritten by a request that is not the main). A scenario named here fails
// on the unchanged rule, so it asserts instead that the pick is still the wrong one (strict xfail): the fix removes the
// name, and a silent change of the rule is caught both ways
// The fix (C4 plus a release-driven hold, 2026-11-23) leaves only accepted limits here; each is a known limit of the
// approved rule, not a bug left for later
static const std::set<std::string> SLOT_PICK_KNOWN_BAD = {
    // accepted limit (user decision Q1): B shares A's 3036-token system prompt (f_sim 0.671 against A's slot), so C4
    // takes A's slot over the stale one; telling two live conversations apart needs per-slot history
    "U-S6 stale",
    // known limit: the review shares main's system prompt, so its LCP ties on both slots; with no f_sim above -sps
    // (off at 0.0, 0.286 under 0.5) the fallback is max LCP then the older slot, which is main's
    "U-S9 shared sys sps 0.0",
    "U-S9 shared sys sps 0.5",
    // known limit beside S8b: a concurrent continuation of the busy main with the other slot empty takes the empty
    // slot; holding it would not help, after the release it would still go to the empty slot (Re-review L-1)
    "U-S17 empty",
};

static void test_server_slot_pick_opencode(testing & t) {
    // token ids: a prefix is a run of ids from its base, so two prefixes share tokens only when their bases are equal
    auto seq = [](llama_token base, int n) {
        llama_tokens toks;
        for (int i = 0; i < n; i++) {
            toks.push_back(base + i);
        }
        return toks;
    };
    auto cat = [](llama_tokens a, const llama_tokens & b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    auto make_prompt = [](const llama_tokens & toks) {
        server_prompt res;
        res.tokens = server_tokens(toks, false);
        return res;
    };
    auto make_task = [](const llama_tokens & toks) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.tokens = server_tokens(toks, false);
        return task;
    };
    const std::vector<common_adapter_lora_info> lora;

    // asserts the correct pick, or for a known-bad scenario that the wrong pick is still made
    auto check = [&](const std::string & name, int id_slot, bool correct) {
        const bool bad = SLOT_PICK_KNOWN_BAD.count(name) > 0;
        t.log(name + ": picked slot " + std::to_string(id_slot) + (correct ? " (correct)" : " (WRONG)"));
        if (bad) {
            t.assert_true(name + ": known bad, picked slot " + std::to_string(id_slot) + ", must still be wrong (remove it from SLOT_PICK_KNOWN_BAD once fixed)", !correct);
        } else {
            t.assert_true(name + ": picked slot " + std::to_string(id_slot), correct);
        }
    };

    // production shapes at ~1/20: the OpenCode system prompt, the reviewer's own system prompt (it replaces OpenCode's)
    const int n_sys_main = 600;
    const int n_sys_rev  = 200;
    const llama_tokens sys_main = seq(1,     n_sys_main);
    const llama_tokens sys_rev  = seq(30000, n_sys_rev);

    server_slot_sched on;
    on.slot_prompt_similarity = 0.1f;
    on.pick_extend = 1;

    server_slot_sched off = on;
    off.pick_extend = 0;

    // U-S6 stale: slot 0 holds a stale unrelated prompt, slot 1 holds A; B shares A's 3036-token system prompt (the
    // 2026-11-23 smoke). No slot is empty and none is extended, so the similarity pass takes A's slot (f_sim 0.671)
    {
        const llama_tokens sys = seq(1, 3036);
        server_prompt p_stale = make_prompt(seq(60000, 408));
        server_prompt p_a     = make_prompt(cat(sys, seq(10000, 1377)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 10, &p_stale },
            { 1, nullptr, false, 20, &p_a },
        };
        const auto task = make_task(cat(sys, seq(20000, 1487)));
        const int id = on.select(slots, task, lora).id_slot;
        check("U-S6 stale", id, id == 0);
    }

    // U-S4 concurrent: main idle on slot 0, review R1 busy on slot 1, review R2 arrives: the only idle slot is main's
    {
        server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
        server_prompt p_r1   = make_prompt(cat(sys_rev, seq(40000, 300)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 30, &p_main },
            { 1, nullptr, true,  25, &p_r1 },
        };
        const auto task = make_task(cat(sys_rev, seq(41000, 600)));
        const auto plan = on.select(slots, task, lora);
        // the hold: main would lose 5000 tokens, more than the busy R1 holds (500), so the task is deferred until R1
        // releases its slot
        check("U-S4 concurrent", plan.id_slot, plan.id_slot == -1 && !plan.update_cache);
    }

    // U-S4b: R1 has finished, so R2 takes R1's slot (f_sim 200/800 against it)
    {
        server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
        server_prompt p_r1   = make_prompt(cat(sys_rev, seq(40000, 300)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 30, &p_main },
            { 1, nullptr, false, 25, &p_r1 },
        };
        const auto plan = on.select(slots, make_task(cat(sys_rev, seq(41000, 600))), lora);
        check("U-S4b R1 idle", plan.id_slot, plan.id_slot == 1 && plan.update_cache);
    }

    // U-S4c: the live main is busy (its task holds 8000 tokens, 1600 processed so far) and the idle slot holds a dead
    // old main of 5000: losing 5000 is less than what the busy slot holds, so no hold. The busy size comes from the
    // slot's task as well as its prompt
    {
        server_prompt p_old  = make_prompt(cat(sys_main, seq(10000, 4400)));
        server_prompt p_busy = make_prompt(cat(sys_main, seq(20000, 1000)));
        server_task busy_task = make_task(cat(sys_main, seq(20000, 7400)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr,    false, 10, &p_old },
            { 1, &busy_task, true,  30, &p_busy },
        };
        const auto plan = on.select(slots, make_task(cat(sys_rev, seq(41000, 600))), lora);
        check("U-S4c busy main, dead old main idle", plan.id_slot, plan.id_slot == 0 && plan.update_cache);
    }

    // U-S4d: the review shares main's system prompt (f_sim 0.286 on main's slot, over -sps) while R1 is busy: main
    // would lose 4400 tokens, more than R1's 900, so the task is held
    {
        server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
        server_prompt p_r1   = make_prompt(cat(sys_main, seq(40000, 300)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 30, &p_main },
            { 1, nullptr, true,  25, &p_r1 },
        };
        const auto task = make_task(cat(sys_main, seq(41000, 1500)));
        const auto plan = on.select(slots, task, lora);
        check("U-S4d shared sys, R1 busy", plan.id_slot, plan.id_slot == -1);
        t.assert_equal("off: U-S4d lands on main (today)", 0, off.select(slots, task, lora).id_slot);
    }

    // U-S4e: R2 and R3 both arrive while R1 is busy: both are held. R1's release requeues both (review M2, in FIFO
    // order): R2 takes R1's slot, and R3, asked while R2 is busy on it, is held again until R2's release
    {
        server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
        server_prompt p_r1   = make_prompt(cat(sys_rev, seq(40000, 300)));
        const auto r2 = make_task(cat(sys_rev, seq(41000, 600)));
        const auto r3 = make_task(cat(sys_rev, seq(42000, 900)));
        const std::vector<server_slot_info> r1_busy = {
            { 0, nullptr, false, 30, &p_main },
            { 1, nullptr, true,  25, &p_r1 },
        };
        const int id2 = on.select(r1_busy, r2, lora).id_slot;
        const int id3 = on.select(r1_busy, r3, lora).id_slot;
        check("U-S4e R2 held", id2, id2 == -1);
        check("U-S4e R3 held", id3, id3 == -1);
        const std::vector<server_slot_info> r1_idle = {
            { 0, nullptr, false, 30, &p_main },
            { 1, nullptr, false, 35, &p_r1 },
        };
        const int id2b = on.select(r1_idle, r2, lora).id_slot;
        check("U-S4e R2 takes R1's slot", id2b, id2b == 1);
        // R2 now busy on slot 1: its task holds 800 tokens, so main (4400) still loses more than the busy slot holds
        server_prompt p_r2 = make_prompt(cat(sys_rev, seq(41000, 600)));
        const std::vector<server_slot_info> r2_busy = {
            { 0, nullptr, false, 30, &p_main },
            { 1, &r2,     true,  40, &p_r2 },
        };
        const int id3b = on.select(r2_busy, r3, lora).id_slot;
        check("U-S4e R3 held while R2 is busy", id3b, id3b == -1);
    }

    // U-S4f (review M2, e2e S4b at SLOTPICK_SCALE 0.1): a release requeues R2 and R3; R2 launches on R1's slot and R3
    // is picked in the same pass, while R2's slot still holds R1's cells (cut to the LCP only when the slot is next
    // processed). Those stale cells are not R2's: the busy size is R2's task (83), not R1's 106 cells, so main (losing
    // 103) is held. Before: max(106, 83) = 106, and main was taken
    {
        const llama_tokens sys_s = seq(30000, 23);
        server_prompt p_main = make_prompt(cat(seq(1, 63), seq(10000, 40)));
        server_prompt p_r1   = make_prompt(cat(sys_s, seq(40000, 83)));
        const auto r2 = make_task(cat(sys_s, seq(41000, 60)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 30, &p_main },
            { 1, &r2,     true,  40, &p_r1 },
        };
        const auto plan = on.select(slots, make_task(cat(sys_s, seq(42000, 67))), lora);
        check("U-S4f R3 held beside R2's stale cells", plan.id_slot, plan.id_slot == -1);
    }

    // U-S17s (review M2): the busy hold must not read a just-launched slot's stale cells either. A review was just
    // launched on slot 0, which still holds an old conversation's 1000 cells; that conversation's next turn arrives,
    // slot 1 holds a tiny dead prompt. The stale cells are cut to the review's LCP once slot 0 is processed, so waiting
    // for slot 0 gains nothing: the turn takes slot 1. Before: busy shares 1000 > 50, held
    {
        const llama_tokens conv = cat(sys_main, seq(10000, 400));
        server_prompt p_stale = make_prompt(conv);
        server_prompt p_tiny  = make_prompt(seq(60000, 50));
        const auto rev = make_task(cat(sys_rev, seq(41000, 300)));
        const std::vector<server_slot_info> slots = {
            { 0, &rev,    true,  30, &p_stale },
            { 1, nullptr, false, 10, &p_tiny },
        };
        const auto plan = on.select(slots, make_task(cat(conv, seq(11000, 200))), lora);
        check("U-S17s turn not held by stale cells", plan.id_slot, plan.id_slot == 1);
    }

    // U-S3 back-to-back and U-S7 big review text: main is the OLDER slot, so a review that no longer matches the
    // previous review falls to LRU and overwrites main. f_sim of R2 against R1 is 200/1700 = 0.118 (U-S3), 200/2200 =
    // 0.091 (U-S7)
    for (const float sps : { 0.1f, 0.0f, 0.5f }) {
        char tag[32];
        snprintf(tag, sizeof(tag), "sps %.1f", sps);

        server_slot_sched s = on;
        s.slot_prompt_similarity = sps;

        {
            server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
            server_prompt p_r1   = make_prompt(cat(sys_rev, seq(40000, 300)));
            const std::vector<server_slot_info> slots = {
                { 0, nullptr, false, 10, &p_main },
                { 1, nullptr, false, 20, &p_r1 },
            };
            const auto task = make_task(cat(sys_rev, seq(41000, 1500)));
            const int id = s.select(slots, task, lora).id_slot;
            check(std::string("U-S3 back-to-back ") + tag, id, id == 1);

            server_slot_sched s_off = s;
            s_off.pick_extend = 0;
            t.assert_equal(std::string("off: U-S3 ") + tag + " as today", sps == 0.1f ? 1 : 0, s_off.select(slots, task, lora).id_slot);
        }

        {
            server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
            server_prompt p_r1   = make_prompt(cat(sys_rev, seq(40000, 1000)));
            const std::vector<server_slot_info> slots = {
                { 0, nullptr, false, 10, &p_main },
                { 1, nullptr, false, 20, &p_r1 },
            };
            const auto task = make_task(cat(sys_rev, seq(41000, 2000)));
            const int id = s.select(slots, task, lora).id_slot;
            check(std::string("U-S7 big review ") + tag, id, id == 1);

            server_slot_sched s_off = s;
            s_off.pick_extend = 0;
            t.assert_equal(std::string("off: U-S7 ") + tag + " lands on main via LRU (today)", 0, s_off.select(slots, task, lora).id_slot);
        }

        // U-S9 shared system prompt: the reviews keep OpenCode's system prompt, so a review matches main as well as
        // the previous review (LCP 600 on both); main is the older slot. Over -sps the tie goes to the smaller loss
        {
            server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
            server_prompt p_r1   = make_prompt(cat(sys_main, seq(40000, 300)));
            const std::vector<server_slot_info> slots = {
                { 0, nullptr, false, 10, &p_main },
                { 1, nullptr, false, 20, &p_r1 },
            };
            const auto task = make_task(cat(sys_main, seq(41000, 1500)));
            const int id = s.select(slots, task, lora).id_slot;
            check(std::string("U-S9 shared sys ") + tag, id, id == 1);

            server_slot_sched s_off = s;
            s_off.pick_extend = 0;
            t.assert_equal(std::string("off: U-S9 ") + tag + " lands on main (today)", 0, s_off.select(slots, task, lora).id_slot);
        }

        // U-S12 dead main: after a compaction slot 1 holds the new main; a review must not take it. The old main on
        // slot 0 is dead and may go. All three share the chat template's first 3 tokens, as real prompts do, so the
        // LCP tie is at 3, not 0 (a tie-break that only treats LCP 0 specially would pass at 0 and fail in real use)
        {
            const llama_tokens tmpl = seq(90000, 3);
            server_prompt p_old = make_prompt(cat(tmpl, cat(sys_main, seq(10000, 4400))));
            server_prompt p_new = make_prompt(cat(tmpl, cat(sys_main, seq(20000, 300))));
            const std::vector<server_slot_info> slots = {
                { 0, nullptr, false, 10, &p_old },
                { 1, nullptr, false, 20, &p_new },
            };
            const auto task = make_task(cat(tmpl, cat(sys_rev, seq(41000, 400))));
            const int id = s.select(slots, task, lora).id_slot;
            check(std::string("U-S12 dead main ") + tag, id, id != 1);
        }
    }

    // a slot with another lora config counts as LCP 0 in the fallback: R1's slot shares the reviewer's system prompt,
    // but its state cannot be reused, so the older slot (LCP 0 too) is taken
    for (const float sps : { 0.0f, 0.1f }) {
        common_adapter_lora_info other;
        other.scale = 0.0f;
        other.ptr   = reinterpret_cast<llama_adapter_lora *>(0x10); // never dereferenced at scale 0
        server_prompt p_r1    = make_prompt(cat(sys_rev, seq(40000, 300)));
        p_r1.lora = { other };
        server_prompt p_title = make_prompt(seq(50000, 300));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 20, &p_r1 },
            { 1, nullptr, false, 10, &p_title },
        };
        server_slot_sched s = on;
        s.slot_prompt_similarity = sps;
        t.assert_equal("on: a lora-mismatched slot counts as LCP 0, the older slot wins", 1,
                       s.select(slots, make_task(cat(sys_rev, seq(41000, 600))), lora).id_slot);
    }

    // U-S16 ext guard: slot 1 holds main's first 230 tokens (a side request), an exact prefix of main's next prompt,
    // which re-templates its tail: it extends slot 1 only but shares 4900 tokens with main's slot. Main must stay
    {
        const llama_tokens main_toks = cat(sys_main, seq(10000, 4400));
        server_prompt p_main = make_prompt(main_toks);
        server_prompt p_side = make_prompt(llama_tokens(main_toks.begin(), main_toks.begin() + 230));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 10, &p_main },
            { 1, nullptr, false, 20, &p_side },
        };
        const auto task = make_task(cat(llama_tokens(main_toks.begin(), main_toks.begin() + 4900), seq(50000, 50)));
        const auto plan = on.select(slots, task, lora);
        check("U-S16 ext guard", plan.id_slot, plan.id_slot == 0 && plan.update_cache);
        t.assert_equal("off: U-S16 lands on main by similarity (today)", 0, off.select(slots, task, lora).id_slot);

        // an extension whose LCP is at least every other idle slot's still wins, unsaved
        const auto plan_ext = on.select(slots, make_task(cat(main_toks, seq(50000, 50))), lora);
        t.assert_true("on: U-S16 main's own extension still goes by ext", plan_ext.id_slot == 0 && !plan_ext.update_cache);
    }

    // U-S17 concurrent continuation (real traffic 2026-11-23 20:21): main is busy on slot 0 with its next turn, and a
    // second request of the same conversation (main's 5000 cells plus other new text) arrives. Slot 1 is tiny, so the
    // loss hold does not fire (36 < 5300); the busy slot shares 5000 tokens, more than slot 1 holds: the task waits
    // and, once main's slot is released, takes it
    {
        const llama_tokens main_toks = cat(sys_main, seq(10000, 4400));
        server_prompt p_main = make_prompt(main_toks);
        server_task busy_task = make_task(cat(main_toks, seq(60000, 300)));
        server_prompt p_tiny = make_prompt(seq(70000, 36));
        server_prompt p_prefix = make_prompt(llama_tokens(main_toks.begin(), main_toks.begin() + 36));
        server_prompt p_empty;
        const auto task = make_task(cat(main_toks, seq(61000, 250)));

        const std::vector<server_slot_info> slots = {
            { 0, &busy_task, true,  30, &p_main },
            { 1, nullptr,    false, 20, &p_tiny },
        };
        const int id = on.select(slots, task, lora).id_slot;
        check("U-S17 tiny", id, id == -1);
        t.assert_equal("off: U-S17 tiny lands on the tiny slot (today)", 1, off.select(slots, task, lora).id_slot);

        // the tiny slot is a prefix of the task (the ext branch): the busy hold applies there too
        const std::vector<server_slot_info> slots_p = {
            { 0, &busy_task, true,  30, &p_main },
            { 1, nullptr,    false, 20, &p_prefix },
        };
        const int id_p = on.select(slots_p, task, lora).id_slot;
        check("U-S17 tiny prefix", id_p, id_p == -1);
        t.assert_equal("off: U-S17 tiny prefix lands on the tiny slot (today)", 1, off.select(slots_p, task, lora).id_slot);

        // after the release: main's slot holds its finished turn, the held task goes there and keeps 5000 cells
        server_prompt p_main_done = make_prompt(cat(main_toks, seq(60000, 300)));
        const std::vector<server_slot_info> slots_r = {
            { 0, nullptr, false, 30, &p_main_done },
            { 1, nullptr, false, 20, &p_tiny },
        };
        const auto plan_r = on.select(slots_r, task, lora);
        check("U-S17 after release", plan_r.id_slot, plan_r.id_slot == 0 && plan_r.update_cache);

        // a request that shares nothing with the busy main (a title) is not held: it takes the tiny slot
        const int id_t = on.select(slots, make_task(seq(80000, 120)), lora).id_slot;
        check("U-S17 title not held", id_t, id_t == 1);

        // known limit: with the other slot EMPTY the empty-slot pick is not held (after a release the continuation
        // would still go to the empty slot, Re-review L-1, as S8b); a relaxed own rule would flip this
        const std::vector<server_slot_info> slots_e = {
            { 0, &busy_task, true,  30, &p_main },
            { 1, nullptr,    false, -1, &p_empty },
        };
        const int id_e = on.select(slots_e, task, lora).id_slot;
        check("U-S17 empty", id_e, id_e == -1);
    }

    // U-S8 edit: the main's last user message is edited (a retry), the LCP runs 4700 of 5000 cached tokens, well past
    // the other slot's 0: main stays on its slot and is saved
    {
        const llama_tokens main_toks = cat(sys_main, seq(10000, 4400));
        server_prompt p_main = make_prompt(main_toks);
        server_prompt p_r1   = make_prompt(cat(sys_rev, seq(40000, 600)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 10, &p_main },
            { 1, nullptr, false, 20, &p_r1 },
        };
        llama_tokens edited(main_toks.begin(), main_toks.begin() + 4700);
        const auto plan = on.select(slots, make_task(cat(edited, seq(50000, 200))), lora);
        check("U-S8 edit", plan.id_slot, plan.id_slot == 0 && plan.update_cache);
    }

    // the switch off picks as before for these shapes: record that U-S6 and U-S4 are not specific to the switch
    {
        server_prompt p_main = make_prompt(cat(sys_main, seq(10000, 4400)));
        server_prompt p_r1   = make_prompt(cat(sys_rev, seq(40000, 300)));
        const std::vector<server_slot_info> slots = {
            { 0, nullptr, false, 30, &p_main },
            { 1, nullptr, true,  25, &p_r1 },
        };
        t.assert_equal("off: U-S4 concurrent also lands on main (today)", 0,
                       off.select(slots, make_task(cat(sys_rev, seq(41000, 600))), lora).id_slot);
    }
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                // MSVC 2019 rejected p.write(int(i)) here with C2664 (cannot convert 'int' to 'T &&')
                int v = i;
                p.write(std::move(v));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_queue: the yields to the task queue, with a wake every yield (upstream) and with the lazy wake
// (LLAMA_SERVER_YIELD=2, C741): the counts of yields and wakes, and that every task is still taken where it was
//

static void test_server_queue_yield(testing & t) {
    for (const bool lazy : { false, true }) {
        t.test(lazy ? "lazy wake" : "a wake every yield", [lazy](testing & t) {
            server_queue q;
            q.set_lazy_wake(lazy);
            // as llama-server: a yield takes reads only
            q.on_yield_takes([](server_task_type type) { return type == SERVER_TASK_TYPE_METRICS; });

            std::mutex m;
            std::condition_variable cv;
            std::vector<std::pair<int, bool>> taken; // task id, taken while yielding

            q.on_new_task([&](server_task && task, bool is_yielding) {
                // as process_single_task: only reads of the server state while yielding
                if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS) {
                    return false;
                }
                std::lock_guard<std::mutex> lock(m);
                taken.emplace_back(task.id, is_yielding);
                cv.notify_all();
                return true;
            });

            auto post = [&](server_task_type type) {
                server_task task(type);
                task.id = q.get_new_id();
                const int id = task.id;
                q.post(std::move(task));
                return id;
            };
            // whether task id was taken (and while yielding or not), waiting up to wait_ms for it
            auto find = [&](int id, int wait_ms, bool & yielding) {
                std::unique_lock<std::mutex> lock(m);
                return cv.wait_for(lock, std::chrono::milliseconds(wait_ms), [&]() {
                    for (const auto & p : taken) {
                        if (p.first == id) {
                            yielding = p.second;
                            return true;
                        }
                    }
                    return false;
                });
            };

            // the order in which the tasks were taken
            auto order = [&](int id) {
                std::lock_guard<std::mutex> lock(m);
                for (size_t i = 0; i < taken.size(); i++) {
                    if (taken[i].first == id) {
                        return (int) i;
                    }
                }
                return -1;
            };

            uint64_t y[5] = {};
            uint64_t w[5] = {};
            bool during_ok = false, during_y = false;
            bool before_ok = false, before_y = false;
            bool cmpl_in_step = true, cmpl_y = true;
            bool next_in_step = true, next_y = true;
            int id_cmpl = -1;
            int id_next = -1;
            int n_steps = 0;

            q.on_update_slots([&]() {
                n_steps++;
                if (n_steps == 1) {
                    // as update_slots at a busy step's start: the loop's own task, which a yield declines
                    id_next = post(SERVER_TASK_TYPE_NEXT_RESPONSE);
                    q.yield_counts(y[0], w[0]);
                    // 1. only a task the yield declines meets it
                    q.yield_to_queue([]() {});
                    q.yield_counts(y[1], w[1]);
                    // 2. a read comes during the yield: answered before the yield ends
                    q.yield_to_queue([&]() {
                        const int id = post(SERVER_TASK_TYPE_METRICS);
                        during_ok = find(id, 10000, during_y);
                    });
                    q.yield_counts(y[2], w[2]);
                    // 3. a read waits when the yield starts: answered in it
                    const int id_before = post(SERVER_TASK_TYPE_METRICS);
                    q.yield_to_queue([&]() {
                        before_ok = find(id_before, 10000, before_y);
                    });
                    q.yield_counts(y[3], w[3]);
                    // 4. a completion comes during the yield: declined, then taken by the loop after this step
                    q.yield_to_queue([&]() {
                        id_cmpl = post(SERVER_TASK_TYPE_COMPLETION);
                    });
                    q.yield_counts(y[4], w[4]);
                    bool unused = false;
                    cmpl_in_step = find(id_cmpl, 0, unused);
                    next_in_step = find(id_next, 0, unused);
                } else {
                    bool yc = true, yn = true;
                    if (id_cmpl >= 0 && find(id_cmpl, 0, yc) && find(id_next, 0, yn)) {
                        cmpl_y = yc;
                        next_y = yn;
                        q.terminate();
                    }
                }
            });

            post(SERVER_TASK_TYPE_COMPLETION); // starts the first step
            std::thread loop([&]() { q.start_loop(); });
            loop.join();

            t.assert_equal("yields", (uint64_t) 4, y[4] - y[0]);
            t.assert_equal("wakes, only the loop's task waits", (uint64_t) (lazy ? 0 : 1), w[1] - w[0]);
            t.assert_equal("wakes, a read during the yield", (uint64_t) 1, w[2] - w[1]);
            t.assert_equal("wakes, a read before the yield", (uint64_t) 1, w[3] - w[2]);
            t.assert_equal("wakes, a completion during the yield", (uint64_t) (lazy ? 0 : 1), w[4] - w[3]);
            t.assert_true("a read that comes during the yield is answered in it", during_ok && during_y);
            t.assert_true("a read waiting at the yield's start is answered in it", before_ok && before_y);
            t.assert_true("neither the loop's task nor the completion is taken during the step", !cmpl_in_step && !next_in_step);
            t.assert_true("both are taken by the loop before the next step", !cmpl_y && !next_y);
            t.assert_true("in the order they were posted", order(id_next) >= 0 && order(id_next) < order(id_cmpl));
            t.assert_equal("steps", 2, n_steps);
        });
    }
}

//
// server_queue: the release wake of deferred tasks with the slot pick on and off
//

// review M2 (TODO #112, 2026-11-24): the slot pick (on) defers a task while a slot is idle (the select() holds,
// admit_defer), so a release that wakes one deferred task lets a woken task that is deferred again spend the wake while
// a runnable task behind it waits. On, a release requeues every deferred task: the one asking for the released slot
// first, then the rest in FIFO order. Off (upstream): one task per release
static void test_server_slot_pick_wake(testing & t) {
    for (const bool all : { false, true }) {
        t.test(all ? "on: a release requeues every deferred task" : "off: a release requeues one deferred task", [all](testing & t) {
            server_queue q;
            std::vector<int> taken;
            std::vector<int> taken_woken;
            size_t n_deferred = 0;
            int id_a = -1, id_b = -1, id_c = -1;
            int n_steps = 0;

            auto make = [&](int id_slot) {
                server_task task(SERVER_TASK_TYPE_COMPLETION);
                task.id      = q.get_new_id();
                task.id_slot = id_slot;
                return task;
            };

            q.on_new_task([&](server_task && task, bool) {
                taken.push_back(task.id);
                // A is deferred again when woken, as admit_defer does with a task too large for the pool
                if (task.id == id_a) {
                    q.defer(std::move(task));
                }
                return true;
            });
            q.on_update_slots([&]() {
                n_steps++;
                if (n_steps == 1) {
                    // the deferred queue: A, C (asks for slot 1), B
                    server_task a = make(-1);
                    server_task c = make(1);
                    server_task b = make(-1);
                    id_a = a.id;
                    id_b = b.id;
                    id_c = c.id;
                    q.defer(std::move(a));
                    q.defer(std::move(c));
                    q.defer(std::move(b));
                    taken.clear();
                    q.pop_deferred_task(1, all); // slot 1 released
                } else {
                    taken_woken = taken;
                    n_deferred  = q.queue_tasks_deferred_size();
                    q.terminate();
                }
            });

            q.post(make(-1)); // starts the first step
            std::thread loop([&]() { q.start_loop(); });
            loop.join();

            if (all) {
                t.assert_true("C (asks for the released slot), then A and B in FIFO order",
                        taken_woken == std::vector<int>({ id_c, id_a, id_b }));
                t.assert_equal("only A, deferred again, is left", (size_t) 1, n_deferred);
            } else {
                t.assert_true("only C is woken", taken_woken == std::vector<int>({ id_c }));
                t.assert_equal("A and B are left", (size_t) 2, n_deferred);
            }
            t.assert_equal("steps", 2, n_steps);
        });
    }
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens", test_server_tokens);
    t.test("utf8",          test_utf8);
    t.test("sse",           test_sse);
    t.test("json_helpers",  test_json_helpers);
    t.test("lora_helpers",  test_lora_helpers);
    t.test("server_prompt_reuse", test_server_prompt_reuse);
    t.test("server_prompt_cache_hold", test_server_prompt_cache_hold);
    t.test("server_slot_pick_extend", test_server_slot_pick_extend);
    t.test("server_slot_pick_opencode", test_server_slot_pick_opencode);
    t.test("server_slot_pick_wake", test_server_slot_pick_wake);
    t.test("server_pipe",   test_server_pipe);
    t.test("server_queue_yield", test_server_queue_yield);
    t.test("decision_escape", test_decision_escape);
    t.test("rerank_template", test_rerank_template);
    t.test("decision_class_scores", test_decision_class_scores);
    t.test("decision_ocr_jev_validation", test_decision_ocr_jev_validation);
    t.test("decision_depth",  test_decision_depth);
    t.test("glob_match",      test_glob_match);
    t.test("dry_sequence_breakers", test_dry_sequence_breakers);
    t.test("stop_strings",    test_stop_strings);
    t.test("speech_convert",  test_speech_convert);
    t.test("pcm_f32_to_s16",  test_pcm_f32_to_s16);

    return t.summary();
}
