import copy
import random
import unittest

from kv_cache_lab.policy import PrefixUtilityPolicy
from kv_cache_lab.reference.base import CachePolicy, ChunkStatus
from kv_cache_lab.store import BlockStore
from kv_cache_lab.trace import Request
from kv_cache_lab.types import CostHints, ReqContext


def context(*keys):
    ctx = ReqContext("r")
    for position, key in enumerate(keys, 1):
        ctx.set_offload_key_position(key, position * 16)
    return ctx


def insert(policy, key, ctx=None, ref=0, chunk_id=0):
    chunk = ChunkStatus(chunk_id)
    chunk.ref_cnt = ref
    policy.insert(key, chunk, ctx or context(key))
    return chunk


class PolicyTests(unittest.TestCase):
    def test_upstream_abstract_contract_is_fully_implemented(self):
        class Contract(PrefixUtilityPolicy, CachePolicy):
            pass
        policy = Contract(3)
        self.assertIsInstance(policy, CachePolicy)
        for name in CachePolicy.__abstractmethods__:
            self.assertTrue(callable(getattr(policy, name)))

    def test_atomic_failure_protected_pinned_pending(self):
        policy = PrefixUtilityPolicy(4)
        for key, ref in [(b"a", 0), (b"b", 1), (b"c", -1), (b"d", 0)]:
            insert(policy, key, ref=ref)
        before = copy.deepcopy(policy.__dict__)
        self.assertIsNone(policy.evict(2, {b"a"}))
        self.assertEqual(policy._clock, before["_clock"])
        self.assertEqual(policy._serial, before["_serial"])
        self.assertEqual(set(policy._entries), set(before["_entries"]))
        self.assertEqual(policy._history, before["_history"])
        self.assertEqual([key for key, _ in policy.evict(1, {b"a"})], [b"d"])
        self.assertEqual(set(policy._entries), {b"a", b"b", b"c"})

    def test_equal_value_preserves_prefix_head(self):
        policy = PrefixUtilityPolicy(3)
        ctx = context(b"head", b"middle", b"tail")
        for key in (b"tail", b"head", b"middle"):
            insert(policy, key, ctx)
        policy.on_request_finished([[b"head", b"middle", b"tail"]], {b"head", b"middle", b"tail"}, set(), ctx)
        self.assertEqual(policy.evict(1, set())[0][0], b"tail")

    def test_true_reuse_outlives_one_time_scan(self):
        policy = PrefixUtilityPolicy(2)
        insert(policy, b"hot")
        for i in range(4):
            policy.on_request_finished([[b"hot"]], set(), {b"hot"}, ReqContext(str(i)))
        insert(policy, b"cold")
        self.assertEqual(policy.evict(1, set())[0][0], b"cold")

    def test_insertions_and_duplicate_finish_do_not_inflate_frequency(self):
        policy = PrefixUtilityPolicy(2)
        ctx = context(b"a")
        insert(policy, b"a", ctx)
        policy.on_request_finished([[b"a", b"a"]], {b"a"}, {b"a"}, ctx)
        for _ in range(100):
            policy.on_request_finished([[b"a"]], set(), {b"a"}, ctx)
        self.assertEqual(policy._entries[b"a"].reused, 0)
        self.assertEqual(policy.describe()["clock"], 1)

    def test_cost_hint_affects_retention(self):
        policy = PrefixUtilityPolicy(2)
        ctx = context(b"cheap", b"expensive")
        ctx.set_state(CostHints({b"cheap": 1.0, b"expensive": 10.0}))
        insert(policy, b"cheap", ctx)
        insert(policy, b"expensive", ctx)
        self.assertEqual(policy.evict(1, set())[0][0], b"cheap")

    def test_invalid_hint_is_rejected_before_any_finalization_mutation(self):
        policy = PrefixUtilityPolicy(2)
        insert(policy, b"a")
        insert(policy, b"b")
        ctx = context(b"a", b"b")
        ctx.set_state(CostHints({b"a": 2.0, b"b": float("nan")}))
        with self.assertRaises(ValueError):
            policy.on_request_finished([[b"a", b"b"]], set(), {b"a", b"b"}, ctx)
        self.assertEqual(policy._clock, 0)
        self.assertEqual(policy._entries[b"a"].cost_ms, 1.0)

    def test_clear_resets_metadata_and_generation(self):
        policy = PrefixUtilityPolicy(2)
        ctx = context(b"a")
        insert(policy, b"a", ctx)
        policy.touch([b"a"], ctx)
        policy.clear()
        insert(policy, b"a", ctx)
        policy.touch([b"a"], ctx)
        self.assertEqual(policy._entries[b"a"].reused, 1)
        self.assertEqual(policy.describe()["history"], 0)

    def test_bounds_and_bad_eviction_counts(self):
        for value in (-1, True, 1.5):
            with self.assertRaises((ValueError, TypeError)):
                PrefixUtilityPolicy(value)
        policy = PrefixUtilityPolicy(0)
        self.assertEqual(policy.evict(0, set()), [])
        self.assertIsNone(policy.evict(1, set()))
        with self.assertRaises(ValueError):
            insert(policy, b"a")
        for value in (-1, True):
            with self.assertRaises((ValueError, TypeError)):
                policy.evict(value, set())

    def test_history_is_bounded_under_long_scan(self):
        policy = PrefixUtilityPolicy(3)
        for i in range(2000):
            if len(policy._entries) == 3:
                self.assertEqual(len(policy.evict(1, set())), 1)
            insert(policy, str(i).encode())
        self.assertLessEqual(len(policy._history), 6)
        self.assertEqual(len(policy._entries), 3)

    def test_randomized_eviction_never_removes_ineligible_chunks(self):
        rng = random.Random(812)
        for _ in range(200):
            policy = PrefixUtilityPolicy(16)
            refs = {}
            for i in range(16):
                key = str(i).encode()
                refs[key] = rng.choice([-1, 0, 0, 1, 2])
                insert(policy, key, ref=refs[key])
            protected = {key for key in refs if rng.random() < 0.2}
            eligible = {key for key in refs if refs[key] == 0 and key not in protected}
            wanted = rng.randrange(18)
            result = policy.evict(wanted, protected)
            if wanted > len(eligible):
                self.assertIsNone(result)
                self.assertEqual(set(policy._entries), set(refs))
            else:
                self.assertEqual(len(result), wanted)
                self.assertTrue({key for key, _ in result} <= eligible)


class StoreTests(unittest.TestCase):
    def test_invalid_derived_cost_cannot_poison_the_next_request(self):
        store = BlockStore("prefix", 1, 2)
        first = store.lookup(Request("a", (1, 2, 3)), use_cost_hints=True)
        store.store(first, {key: b"first" for key in first.keys})
        store.finish(first)
        with self.assertRaises(ValueError):
            invalid = store.lookup(Request("bad", (4, 5, 6), estimated_ms_per_token=1e308), use_cost_hints=True)
            store.store(invalid, {key: b"invalid" for key in invalid.keys})
        next_access = store.lookup(Request("next", (7, 8, 9)), use_cost_hints=True)
        self.assertTrue(store.store(next_access, {key: b"next" for key in next_access.keys}))
        store.finish(next_access)
        self.assertEqual(store.resident_chunks, 1)

    def test_insert_failure_returns_its_reserved_slot(self):
        store = BlockStore("prefix", 1, 2)
        first = store.lookup(Request("a", (1, 2, 3)))
        real_insert = store.policy.insert
        def fail(*args):
            raise RuntimeError("injected insert failure")
        store.policy.insert = fail
        with self.assertRaisesRegex(RuntimeError, "injected"):
            store.store(first, {key: b"first" for key in first.keys})
        store.policy.insert = real_insert
        store.finish(first)
        self.assertEqual(len(store._free), 1)
        second = store.lookup(Request("b", (4, 5, 6)))
        self.assertTrue(store.store(second, {key: b"second" for key in second.keys}))
        store.finish(second)

    def test_all_policies_load_identical_values_and_never_exceed_budget(self):
        for name in ("lru", "arc", "prefix"):
            with self.subTest(name=name):
                store = BlockStore(name, 3, 2)
                request = Request("a", (3, 4, 5, 6, 7))
                access = store.lookup(request)
                self.assertFalse(access.hits)
                store.store(access, {key: i for i, key in enumerate(access.keys)})
                store.finish(access)
                second = store.lookup(Request("b", request.tokens))
                self.assertEqual(second.payloads, [0, 1])
                self.assertIsNone(store.policy.evict(2, set()))
                store.finish(second)
                self.assertEqual(store.resident_chunks, 2)

    def test_capacity_failure_does_not_leave_partial_store(self):
        store = BlockStore("prefix", 1, 2)
        access = store.lookup(Request("a", (1, 2, 3, 4, 5)))
        self.assertFalse(store.store(access, {key: key for key in access.keys}))
        self.assertEqual(store.resident_chunks, 0)
        self.assertEqual(len(store._free), 1)
        store.finish(access)

    def test_partial_prefix_stops_at_first_missing_block(self):
        store = BlockStore("prefix", 3, 2)
        req = Request("a", (1, 2, 3, 4, 5))
        first = store.lookup(req)
        store.store(first, {first.keys[1]: b"tail-only"})
        store.finish(first)
        access = store.lookup(Request("b", req.tokens))
        self.assertEqual(access.payloads, [])
        store.finish(access)

