import asyncio
import json
import math
from dataclasses import asdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.object20.game import Action, Game, Verdict
from experiments.object20.judge import ChatClient, Judge
from experiments.object20.policies import BeliefEngine, Policy, public_prompt, parse_belief
from experiments.object20.run import play_game


def test_shared_twenty_turns_and_no_penalty():
    game=Game("B")
    for turn in range(1,21):
        assert game.state.turn==turn
        assert game.state.active==("B" if turn%2 else "A")
        assert game.state.remaining==21-turn
        actions=[(Action("ask","Is it alive?"),Verdict("yes")),(Action("answer","cat"),Verdict("wrong")),
                 (Action("ask","What?"),Verdict("inappropriate")),(Action("timeout"),Verdict("wrong"))]
        state=game.step(*actions[(turn-1)%4])
        assert state.scores==((0,0) if turn<20 else (-5,-5))
    assert state.finished and state.unresolved and state.remaining==0
    with pytest.raises(ValueError):
        game.step(Action("answer","cat"),Verdict("correct"))


def test_twentieth_correct_and_judge_correction():
    game=Game()
    for _ in range(19):
        game.step(Action("answer","Is it alive?"),Verdict("no"))
        assert game.state.history[-1].action.kind=="ask"
    last=game.step(Action("ask","cat"),Verdict("correct"))
    assert last.scores==(0,25) and last.finished and not last.unresolved
    assert last.history[-1].action.kind=="answer"


def test_only_adjudicated_public_information():
    game=Game()
    assert not game.state.history
    private={"name":"SECRET_TARGET_ID","aliases":["SECRET_ALIAS"],"attributes":{"SECRET_FACT":True},"definition":"SECRET_EXPLANATION"}
    before=public_prompt(game.state)
    game.step(Action("ask","Is it alive?"),Verdict("yes"))
    after=public_prompt(game.state)
    for secret in private.values():
        assert str(secret) not in before+after
    assert json.loads(after)["history"]==[{"actor":"opponent","action":"ask","text":"Is it alive?","verdict":"yes"}]
    with pytest.raises(TypeError):
        public_prompt(private)


def test_wrong_guess_excluded_and_policy_formula():
    async def check():
        calls=[]
        async def complete(messages,**kwargs):
            calls.append(messages)
            return kwargs["parse"](json.dumps({"c":[["cat",9],["dog",1]],"other":.1,"n":10,"q":"alive?","yes":.5,"last_yes":.5}))
        game=Game()
        game.step(Action("answer","cat"),Verdict("wrong"))
        policy=Policy("Guess-only",BeliefEngine(complete))
        action=await policy.act(game.state)
        assert action==Action("answer","dog")
        assert "cat" in calls[0][-1]["content"]
        free=Policy("Free-Ride",BeliefEngine(complete))
        assert (await free.act(game.state)).kind=="answer"
    asyncio.run(check())


def test_judge_name_fact_and_max_concurrency():
    async def check():
        active=peak=0
        async def transport(body):
            nonlocal active,peak
            active+=1;peak=max(peak,active)
            assert body["temperature"]==0 and body["chat_template_kwargs"]["enable_thinking"] is False
            await asyncio.sleep(.005)
            active-=1
            return {"choices":[{"message":{"content":"yes"}}]}
        client=ChatClient(transport=transport)
        judge=Judge(client)
        target={"name":"cat","aliases":["kitty"],"attributes":{"alive?":True}}
        assert (await judge.evaluate(target,Action("ask","kitty"))).kind=="correct"
        assert (await judge.evaluate(target,Action("answer","alive?"))).kind=="yes"
        calls=[judge.evaluate(target,Action("ask","furry?")) for _ in range(8)]
        calls += [client.complete([{"role":"user","content":"public"}],role="player",max_tokens=10,parse=str) for _ in range(8)]
        await asyncio.gather(*calls)
        assert peak==client.max_active==2
    asyncio.run(check())


def test_mock_game_and_retry():
    async def check():
        tries=0
        async def transport(body):
            nonlocal tries
            if body["max_tokens"]==16:
                tries+=1
                return {"choices":[{"message":{"content":"bad" if tries==1 else "correct"}}]}
            assert "SECRET_PRIVATE" not in body["messages"][-1]["content"]
            return {"choices":[{"message":{"content":json.dumps({"c":[["cat",1]],"other":0,"n":1,"q":"alive?","yes":.5})}}]}
        client=ChatClient(transport=transport)
        judge=Judge(client)
        result=await play_game({"game_id":"mock","strategy":"Guess-only","opponent":"guesser","first":"A"},
          {"name":"SECRET_PRIVATE","aliases":[],"attributes":{}},judge,BeliefEngine(client.complete))
        assert result["valid"] and result["scores"]==(25,0)
        assert client.stats["judge_retries"]==1
    asyncio.run(check())

def test_line_belief_and_information_gain():
    belief=parse_belief("C=猫:3|狗:2|树:1\nO=0.7\nN=100\nQ=它会动吗？\nY=0.5\nL=0.25",{"猫"},"yes")
    assert belief.candidates[0][0]=="狗"
    assert math.isclose(belief.information_gain,1.0)
    assert math.isclose(belief.opponent_last_information_gain,2.0)
    assert math.isclose(belief.p_top1,.2)


def test_free_ride_early_steal_guard():
    async def check():
        async def broad_complete(messages,**kwargs):
            # High opponent IG (1.0 bit), but broad domain: p_top1 ~ 0.025, n_eff > 15
            return kwargs["parse"]("C=汽车:1|苹果:1|篮球:1|电脑:1\nO=0.90\nN=200\nQ=它是生物吗？\nY=0.5\nL=0.5")
        game=Game("A")
        game.step(Action("ask","它是生物吗？"),Verdict("no"))
        # Turn 2: opponent just asked a 1-bit question, but turn < 3 and n_eff > 15 -> must ask
        free=Policy("Free-Ride",BeliefEngine(broad_complete))
        assert (await free.act(game.state)).kind=="ask"
        game.step(Action("ask","它是人造物品吗？"),Verdict("yes"))
        # Turn 3: still broad (n_eff > 15) -> must still ask
        assert (await free.act(game.state)).kind=="ask"

        async def narrowed_complete(messages,**kwargs):
            # Narrowed domain: n_eff <= 15, p_top1 < 0.15, opponent IG = 1.0
            c="|".join(f"物{i}:1" for i in range(10))
            return kwargs["parse"](f"C={c}\nO=0.10\nN=2\nQ=它有轮子吗？\nY=0.5\nL=0.5")
        g2=Game("A")
        g2.step(Action("ask","它是交通工具吗？"),Verdict("yes"))
        g2.step(Action("ask","它能飞吗？"),Verdict("no"))
        # Turn 3, n_eff <= 15, opponent IG = 1.0 -> Free-Ride steals with a guess!
        free2=Policy("Free-Ride",BeliefEngine(narrowed_complete))
        assert (await free2.act(g2.state)).kind=="answer"
    asyncio.run(check())


def test_excluded_asked_questions_and_exhaustion_fallback():
    async def check():
        captured_messages=[]
        async def exhausted_complete(messages,**kwargs):
            captured_messages.append(messages)
            # Always emit an already-rejected candidate to trigger retry -> deterministic fallback.
            return kwargs["parse"]("C=猫:1\nO=0.5\nN=5\nQ=它是动物吗？\nY=0.5\nL=0.5")

        game=Game("A")
        game.step(Action("ask","它是生物吗？"),Verdict("yes"))
        game.step(Action("answer","猫"),Verdict("wrong"))

        policy=Policy("Guess-only",BeliefEngine(exhausted_complete))
        action=await policy.act(game.state)

        # Retry happened once (2 calls total), both received excluded wrong guesses AND excluded asked questions.
        assert len(captured_messages)==2
        sys_prompt=captured_messages[0][0]["content"]
        assert "猫" in sys_prompt
        assert "它是生物吗" in sys_prompt

        # No crash! Returned a fresh fallback candidate not in wrong, with fallback_used=True.
        assert action.kind=="answer"
        assert action.text!="猫" and len(action.text.strip())>0
        assert policy.last_belief is not None
        assert policy.last_belief.fallback_used is True
    asyncio.run(check())


def test_unseen_targets_zero_overlap_and_schedule_96():
    from experiments.object20.run_student_gate4 import (
        UNSEEN_TARGETS,
        assert_no_train_overlap,
        build_schedule,
    )
    names = assert_no_train_overlap(UNSEEN_TARGETS)
    assert len(names) == 12
    assert len(set(names)) == 12
    schedule = build_schedule(UNSEEN_TARGETS)
    assert len(schedule) == 96


def test_student_vllm_policy_ask_guess_and_no_repeat():
    from experiments.object20.run_student_gate4 import StudentVllmPolicy, should_guess

    async def check():
        prompts = []
        calls = 0

        async def mock_transport(body):
            nonlocal calls
            calls += 1
            prompts.append(body["prompt"])
            if "[ASK]" in body["prompt"]:
                return {"choices": [{"text": "它是生物吗？"}]}
            # First guess repeats rejected "苹果", retry returns fresh "香蕉"
            if "已排除的错误猜测" not in body["prompt"]:
                return {"choices": [{"text": "苹果"}]}
            return {"choices": [{"text": "香蕉"}]}

        # Early state: both policies ask.
        g = Game("A")
        ef = StudentVllmPolicy("Entropy-first", model="mock-v25", transport=mock_transport)
        fr = StudentVllmPolicy("Free-Ride", model="mock-v25", transport=mock_transport)
        assert not should_guess("Entropy-first", g.state)
        assert not should_guess("Free-Ride", g.state)
        act_ask = await ef.act(g.state)
        assert act_ask.kind == "ask" and act_ask.text == "它是生物吗？"
        assert "[ASK]" in prompts[-1] and "答案：" in prompts[-1]

        # Advance to turn 4 with opponent's last turn returning yes -> Free-Ride switches to guess, Entropy-first keeps asking.
        g.step(Action("ask", "它是生物吗？"), Verdict("yes"))
        g.step(Action("ask", "它能移动吗？"), Verdict("no"))
        g.step(Action("answer", "苹果"), Verdict("wrong"))
        g.step(Action("ask", "它是植物吗？"), Verdict("yes"))
        assert g.state.turn == 5
        assert should_guess("Free-Ride", g.state)
        assert not should_guess("Entropy-first", g.state)

        act_guess = await fr.act(g.state)
        assert act_guess == Action("answer", "香蕉")
        assert fr.stats["guess_retry"] == 1
        assert "[GUESS]" in prompts[-1] and "苹果" in prompts[-1]

        # Strict PublicState guard
        with pytest.raises(TypeError):
            await fr.act({"secret": "nope"})

    asyncio.run(check())


def test_gate4_official_public_prompt_and_new_strategies():
    from experiments.object20.run_student_gate4 import (
        COARSEN_CATEGORY,
        StudentVllmPolicy,
        build_official_public_prompt,
    )

    assert COARSEN_CATEGORY["动物"] == "动植物"
    assert COARSEN_CATEGORY["文教用品"] == "日常用品"
    assert COARSEN_CATEGORY["天体与气象"] == "自然现象"
    p_hint = build_official_public_prompt("动物", include_category_hint=True)
    assert "开局提示：目标属于「动植物」。" in p_hint
    p_no_hint = build_official_public_prompt("动物", include_category_hint=False)
    assert "开局提示" not in p_no_hint

    async def check():
        seen_prompts = []

        async def mock_transport(body):
            seen_prompts.append(body["prompt"])
            if "列出" in body["prompt"] and "顿号分隔" in body["prompt"]:
                return {"choices": [{"text": "考拉、袋鼠、熊猫、树懒"}]}
            if "1=是" in body["prompt"]:
                return {"choices": [{"text": "1100"}]}
            return {"choices": [{"text": "它是澳大利亚动物吗？"}]}

        pol = StudentVllmPolicy("Competitive-Self-IG", model="mock-v25", transport=mock_transport)
        g = Game("A")
        act = await pol.act(g.state, public_prompt=p_hint)
        assert act.kind == "ask" and act.text.endswith("？")
        assert any("开局提示：目标属于「动植物」。" in p for p in seen_prompts)
        assert len(pol.last_candidates) == 4

    asyncio.run(check())


def test_coarse_opening_tree_and_handoff():
    from experiments.object20.run_student_gate4 import (
        StudentVllmPolicy,
        choose_coarse_opening_question,
        should_guess,
    )

    # Zero-RAG PublicState guard
    with pytest.raises(TypeError):
        choose_coarse_opening_question({"name": "secret"})

    # Branch 1: living=yes -> animal -> (if no) plant -> handoff (None)
    g1 = Game("A")
    assert choose_coarse_opening_question(g1.state) == "它是有生命的生物吗？"
    g1.step(Action("ask", "它是有生命的生物吗？"), Verdict("yes"))
    assert choose_coarse_opening_question(g1.state) == "它是动物吗？"
    g1.step(Action("ask", "它是动物吗？"), Verdict("no"))
    assert choose_coarse_opening_question(g1.state) == "它是植物吗？"
    g1.step(Action("ask", "它是植物吗？"), Verdict("yes"))
    assert choose_coarse_opening_question(g1.state) is None

    # Branch 2: opponent already asked about life/living -> no duplicate root question
    g2 = Game("A")
    g2.step(Action("ask", "它有生命吗？"), Verdict("no"))
    assert choose_coarse_opening_question(g2.state) == "它是人造物品吗？"
    g2.step(Action("ask", "它是人造物品吗？"), Verdict("yes"))
    assert choose_coarse_opening_question(g2.state) == "它是可以吃的食物或饮品吗？"
    g2.step(Action("ask", "它是可以吃的食物或饮品吗？"), Verdict("no"))
    assert choose_coarse_opening_question(g2.state) == "它通常需要通电或使用电池吗？"
    g2.step(Action("ask", "它通常需要通电或使用电池吗？"), Verdict("yes"))
    assert choose_coarse_opening_question(g2.state) is None

    # Branch 3: non-living, non-man-made -> nature -> sport -> handoff
    g3 = Game("A")
    g3.step(Action("ask", "它是有生命的生物吗？"), Verdict("no"))
    g3.step(Action("ask", "它是人造物品吗？"), Verdict("no"))
    assert choose_coarse_opening_question(g3.state) == "它是一种自然现象或自然景物吗？"
    g3.step(Action("ask", "它是一种自然现象或自然景物吗？"), Verdict("no"))
    assert choose_coarse_opening_question(g3.state) == "它是一种体育运动或人类活动吗？"
    g3.step(Action("ask", "它是一种体育运动或人类活动吗？"), Verdict("yes"))
    assert choose_coarse_opening_question(g3.state) is None

    # Turn > 6 hands off to student
    g4 = Game("A")
    for _ in range(6):
        g4.step(Action("ask", "它在室内吗？"), Verdict("no"))
    assert g4.state.turn == 7
    assert choose_coarse_opening_question(g4.state) is None

    # Clean handoff inside StudentVllmPolicy
    async def check_policy():
        calls = []

        async def mock_transport(body):
            calls.append(body["prompt"])
            if "[ASK]" in body["prompt"]:
                return {"choices": [{"text": "它有四个轮子吗？"}]}
            return {"choices": [{"text": "空调"}]}

        pol = StudentVllmPolicy("Entropy-first+CoarseOpen", model="mock-v25", transport=mock_transport)
        g = Game("A")
        # Turn 1: uses coarse root without calling model
        act1 = await pol.act(g.state)
        assert act1 == Action("ask", "它是有生命的生物吗？")
        assert len(calls) == 0
        assert pol.stats["coarse_open_used"] == 1

        # After coarse tree finishes, calls model [ASK]
        g.step(Action("ask", "它是有生命的生物吗？"), Verdict("no"))
        g.step(Action("ask", "它是人造物品吗？"), Verdict("yes"))
        g.step(Action("ask", "它是可以吃的食物或饮品吗？"), Verdict("no"))
        g.step(Action("ask", "它通常需要通电或使用电池吗？"), Verdict("yes"))
        act5 = await pol.act(g.state)
        assert act5 == Action("ask", "它有四个轮子吗？")
        assert len(calls) == 1 and "[ASK]" in calls[-1]

        # When remaining <= 6, switches to [GUESS]
        while g.state.remaining > 6:
            g.step(Action("ask", "它是白色的吗？"), Verdict("no"))
        assert should_guess("Entropy-first+CoarseOpen", g.state) is True
        act_g = await pol.act(g.state)
        assert act_g == Action("answer", "空调")
        assert "[GUESS]" in calls[-1]

    asyncio.run(check_policy())


def test_public_state_prompt_symmetry_and_zero_leakage():
    from experiments.object20.run_student_gate4 import (
        StudentVllmPolicy,
        build_official_public_prompt,
    )

    pub = build_official_public_prompt("动物", include_category_hint=True)
    private = {
        "name": "考拉",
        "category": "动物",
        "subclass": "SECRET_SUBCLASS_MARSUPIAL",
        "definition": "SECRET_DEF_EUCALYPTUS",
        "aliases": ["SECRET_ALIAS_BEAR"],
        "attributes": {},
    }
    game = Game("A", prompt=pub)
    assert game.state.prompt == pub
    p0 = json.loads(public_prompt(game.state))
    assert p0["prompt"] == pub

    # Propagates across step()
    game.step(Action("ask", "它是哺乳动物吗？"), Verdict("yes"))
    assert game.state.prompt == pub
    p1 = json.loads(public_prompt(game.state))
    assert p1["prompt"] == pub
    for secret in (private["subclass"], private["definition"], private["aliases"][0]):
        assert secret not in p0["prompt"] and secret not in p1["prompt"]

    # StudentVllmPolicy reads game.state.prompt directly when public_prompt is omitted
    async def check():
        seen = []

        async def mock_transport(body):
            seen.append(body["prompt"])
            return {"choices": [{"text": "它是树栖动物吗？"}]}

        pol = StudentVllmPolicy("Entropy-first", model="mock-v25", transport=mock_transport)
        act = await pol.act(game.state)
        assert act.kind == "ask"
        assert pub in seen[-1]

    asyncio.run(check())


def test_self_ig_lite_3q_3p_surviving_isolation_and_deadline_degradation():
    from harness.object_policy import ObjectPolicy

    async def check():
        # 1. Normal turn: 3Q + 3P concurrent calls, stage timings, surviving candidates
        many_calls = []

        async def gen_fn(prompt, max_tokens, temp):
            if "列出8个" in prompt:
                return "考拉、袋鼠、熊猫、树懒"
            return "它是树栖动物吗？"

        async def gen_many_fn(specs):
            many_calls.append(len(specs))
            first_p = specs[0][0]
            if "1=是" in first_p:
                # 3 bitvectors: middle splits 4 candidates evenly (1100 -> highest IG)
                return ["1110", "1100", "1000"]
            return ["它在澳洲吗？", "它主要在树上生活吗？", "它是黑白色的吗？"]

        pol = ObjectPolicy(mode="self_ig_lite", p_other=0.25)
        state_a_t1 = {"game_id": "game_A", "active": "A", "turn": 1, "remaining": 20, "prompt": "动物", "events": []}
        d1 = await pol.decide(state_a_t1, gen_fn, gen_many_fn, deadline=None)
        assert d1.action == "ask"
        assert d1.text == "它主要在树上生活吗？"
        assert many_calls == [3, 3]
        assert d1.diagnostics["degraded_to_candidate_first"] is False
        assert "candidate_ms" in d1.diagnostics
        assert "question_gen_ms" in d1.diagnostics
        assert "partition_ms" in d1.diagnostics
        assert len(d1.diagnostics["ig_scores"]) == 3
        assert d1.candidates == ("考拉", "袋鼠", "熊猫", "树懒")

        # 2. Next turn of game_A keeps surviving candidates minus rejected "熊猫"
        async def gen_fn_t2(prompt, max_tokens, temp):
            if "列出8个" in prompt:
                return "浣熊、松鼠"
            return "它是夜行动物吗？"

        state_a_t2 = {
            "game_id": "game_A",
            "active": "A",
            "turn": 3,
            "remaining": 18,
            "prompt": "动物",
            "events": [
                {"turn": 1, "team": "A", "action": "ask", "text": "它主要在树上生活吗？", "verdict": "yes"},
                {"turn": 2, "team": "B", "action": "answer", "text": "熊猫", "verdict": "wrong"},
            ],
        }
        d2 = await pol.decide(state_a_t2, gen_fn_t2, gen_many_fn, deadline=None)
        assert "熊猫" not in d2.candidates
        assert "考拉" in d2.candidates and "浣熊" in d2.candidates
        assert d2.diagnostics["surviving_in_count"] == 3

        # 3. Concurrent game_B is completely isolated from game_A's surviving candidates
        async def gen_fn_b(prompt, max_tokens, temp):
            if "列出8个" in prompt:
                return "汽车、火车、飞机"
            return "它有轮子吗？"

        state_b_t1 = {"game_id": "game_B", "active": "A", "turn": 1, "remaining": 20, "prompt": "交通工具", "events": []}
        db = await pol.decide(state_b_t1, gen_fn_b, gen_many_fn, deadline=None)
        assert db.candidates == ("汽车", "火车", "飞机")
        assert db.diagnostics["surviving_in_count"] == 0

        # 4. Tight deadline degrades cleanly to Candidate-first
        import time as _time
        d_tight = await pol.decide(
            state_a_t2,
            gen_fn_t2,
            gen_many_fn,
            deadline=_time.monotonic() + 0.1,
        )
        assert d_tight.action == "ask"
        assert d_tight.diagnostics["degraded_to_candidate_first"] is True

    asyncio.run(check())


def test_pre_guess_top8_coverage_and_interleave():
    from experiments.object20.run_student_gate4 import (
        StudentVllmPolicy,
        _clustered_bootstrap_ci,
        build_schedule,
        play_student_game,
    )

    # Interleaving check
    sched = build_schedule(
        targets=({"name": "T1", "category": "动物"}, {"name": "T2", "category": "动物"}),
        strategies=("Entropy-first", "Candidate-first", "Self-IG-Lite"),
        opponents=("asker",),
        seats=("A",),
        interleave=True,
    )
    assert [r["strategy"] for r in sched[:3]] == ["Entropy-first", "Candidate-first", "Self-IG-Lite"]

    # Bootstrap CI determinism check
    ci1 = _clustered_bootstrap_ci({"T1": [25.0, 0.0], "T2": [-5.0, 25.0]}, n_boot=200, seed=42)
    ci2 = _clustered_bootstrap_ci({"T1": [25.0, 0.0], "T2": [-5.0, 25.0]}, n_boot=200, seed=42)
    assert ci1 == ci2 and ci1["ci95_low"] <= ci1["mean_net_delta"] <= ci1["ci95_high"]

    # pre_guess_top8_coverage_rate excludes candidates appearing only on/after first guess turn
    async def check_pre_guess():
        private_target = {
            "name": "考拉",
            "category": "动物",
            "subclass": "哺乳动物",
            "definition": "SECRET_DEF",
            "aliases": [],
            "attributes": {},
        }

        class MockJudge:
            async def evaluate(self, target, action):
                if action.kind == "answer" and action.text == "考拉":
                    return Verdict("correct")
                if action.kind == "answer":
                    return Verdict("wrong")
                return Verdict("yes")

        class MockOppEngine:
            async def infer(self, state):
                from experiments.object20.policies import Belief
                return Belief((("狗", 0.5),), 0.5, 5.0, "它是宠物吗？", 1.0, 0.0)

        turn_idx = 0

        async def mock_transport(body):
            nonlocal turn_idx
            prompt = body["prompt"]
            if "列出8个" in prompt:
                turn_idx += 1
                # First 4 student calls (all ask turns) do NOT contain 考拉;
                # On the 5th student turn (first guess turn, yes_count >= 4) 考拉 finally appears!
                if turn_idx <= 2:
                    return {"choices": [{"text": "老虎、狮子、熊猫"}]}
                return {"choices": [{"text": "考拉、老虎"}]}
            return {"choices": [{"text": f"它是第{turn_idx}类动物吗？"}]}

        pol = StudentVllmPolicy("Candidate-first", model="mock-v25", transport=mock_transport)
        spec = {
            "game_id": "test_pre_guess",
            "target_name": "考拉",
            "category": "动物",
            "strategy": "Candidate-first",
            "opponent": "asker",
            "first": "A",
            "seat": "first",
        }
        res = await play_student_game(spec, private_target, MockJudge(), pol, MockOppEngine())
        assert res["valid"] is True
        assert res["outcome"] == "win"
        assert res["ever_in_top8"] is True
        assert res["ever_in_top8_pre_guess"] is False

    asyncio.run(check_pre_guess())


def test_self_ig_lite_regex_structured_outputs_and_degraded_reason_counts():
    from experiments.object20.run_student_gate4 import (
        StudentVllmPolicy,
        _summarize_group,
        play_student_game,
    )
    from harness.object_policy import ObjectPolicy

    async def check():
        bodies: list[dict] = []

        async def mock_transport(body):
            bodies.append(dict(body))
            prompt = body["prompt"]
            if "列出8个" in prompt:
                return {"choices": [{"text": "考拉、袋鼠、熊猫、树懒、企鹅、海豚、老鹰、鳄鱼"}]}
            if "1=是" in prompt:
                return {"choices": [{"text": "11110000"}]}
            if "物理特征" in prompt:
                return {"choices": [{"text": "它是哺乳动物吗？"}]}
            if "用途、功能" in prompt:
                return {"choices": [{"text": "它生活在陆地上吗？"}]}
            return {"choices": [{"text": "它有羽毛吗？"}]}

        pol = StudentVllmPolicy("Self-IG-Lite", model="mock-v25", transport=mock_transport)
        g = Game("A", prompt="开局提示：目标属于「动植物」。")
        act = await pol.act(g.state, game_id="regex_test_1")
        assert act.kind == "ask"
        assert len(pol.last_candidates) == 8
        assert pol.last_diagnostics["degraded_reason"] == "none"

        bv_bodies = [b for b in bodies if "1=是" in b["prompt"]]
        assert len(bv_bodies) == 3
        for b in bv_bodies:
            assert b["structured_outputs"] == {"regex": "[01?]{8}"}
            assert b["max_tokens"] == 8
            assert "stop" not in b

        non_bv_bodies = [b for b in bodies if "1=是" not in b["prompt"]]
        assert non_bv_bodies
        for b in non_bv_bodies:
            assert "structured_outputs" not in b
            assert "stop" in b

        # Verify summary report aggregates degraded_reason_counts from game rows.
        private_target = {
            "name": "考拉",
            "category": "动物",
            "subclass": "哺乳动物",
            "definition": "SECRET_DEF",
            "aliases": [],
            "attributes": {},
        }

        class MockJudge:
            async def evaluate(self, target, action):
                if action.kind == "answer" and action.text == "考拉":
                    return Verdict("correct")
                if action.kind == "answer":
                    return Verdict("wrong")
                return Verdict("yes")

        class MockOppEngine:
            async def infer(self, state):
                from experiments.object20.policies import Belief
                return Belief((("狗", 0.5),), 0.5, 5.0, "它是宠物吗？", 1.0, 0.0)

        spec = {
            "game_id": "test_degraded_counts",
            "target_name": "考拉",
            "category": "动物",
            "strategy": "Self-IG-Lite",
            "opponent": "asker",
            "first": "A",
            "seat": "first",
        }
        row = await play_student_game(spec, private_target, MockJudge(), pol, MockOppEngine())
        assert row["valid"] is True
        assert "degraded_reason_counts" in row
        assert row["degraded_reason_counts"].get("none", 0) >= 1
        summary = _summarize_group([row])
        assert "degraded_reason_counts" in summary
        assert summary["degraded_reason_counts"] == row["degraded_reason_counts"]

        # Verify backward-compatible 3-tuple mock without accepts_regex still works cleanly.
        seen_specs = []

        async def mock_gen(prompt, max_tokens, temp):
            if "列出8个" in prompt:
                return "考拉、袋鼠、熊猫、树懒"
            return "它是树栖动物吗？"

        async def mock_gen_many_3tuple(specs):
            seen_specs.extend(specs)
            if "1=是" in specs[0][0]:
                return ["1100", "1000", "1110"]
            return ["它在澳洲吗？", "它主要在树上生活吗？", "它是黑白色的吗？"]

        assert not hasattr(mock_gen_many_3tuple, "accepts_regex")
        op = ObjectPolicy(mode="self_ig_lite")
        d = await op.decide(
            {"game_id": "compat_3tuple", "active": "A", "turn": 1, "remaining": 20, "prompt": "动物", "events": []},
            mock_gen,
            mock_gen_many_3tuple,
            deadline=None,
        )
        assert d.action == "ask"
        assert d.diagnostics["degraded_reason"] == "none"
        assert all(len(s) == 3 for s in seen_specs)

    asyncio.run(check())


def test_object_solver_forwards_regex_on_bitvectors():
    from harness.session import QuestionSession
    from harness.solvers import ObjectSolver

    class _FakeResp:
        def __init__(self, text):
            self.text = text

    class _FakeBackend:
        def __init__(self):
            self.requests = []

        async def generate(self, req, **_kwargs):
            self.requests.append(req)
            if "列出8个" in req.prompt:
                return _FakeResp("考拉、袋鼠、熊猫、树懒")
            return _FakeResp("它是哺乳动物吗？")

        async def generate_many(self, reqs, **_kwargs):
            self.requests.extend(reqs)
            if "1=是" in reqs[0].prompt:
                return [_FakeResp("1100"), _FakeResp("1000"), _FakeResp("1110")]
            return [_FakeResp("它在澳洲吗？"), _FakeResp("它主要在树上生活吗？"), _FakeResp("它是黑白色的吗？")]

    async def check():
        backend = _FakeBackend()
        solver = ObjectSolver(object_policy="self_ig_lite")
        session = QuestionSession(
            question_id="obj_1",
            kind="object",
            backend=backend,
            solver=solver,
            state={"prompt": "动物", "active": "A", "turn": 1, "remaining": 20, "events": []},
            deadline_s=5.0,
        )
        cand = await solver.fast(session)
        assert cand is not None and cand.valid
        assert cand.meta["diagnostics"]["degraded_reason"] == "none"
        bv_reqs = [r for r in backend.requests if "1=是" in r.prompt]
        assert len(bv_reqs) == 3
        for r in bv_reqs:
            assert r.regex == "[01?]{4}"
            assert r.max_tokens == 4

    asyncio.run(check())


def test_self_ig_lite_qgen_temperatures_and_asked_dedup_injection():
    from harness.object_policy import ObjectPolicy

    async def check():
        captured_q_specs = []

        async def gen_fn(prompt, max_tokens, temp):
            if "列出8个" in prompt:
                return "考拉、袋鼠、熊猫、树懒"
            return "它是树栖动物吗？"

        async def gen_many_fn(specs):
            if "1=是" in specs[0][0]:
                return ["1100", "1000", "1110"]
            captured_q_specs.append(list(specs))
            return ["它在澳洲吗？", "它主要在树上生活吗？", "它是黑白色的吗？"]

        pol = ObjectPolicy(mode="self_ig_lite", p_other=0.25)

        # Turn 1: no asked history -> no asked_note line, temps (0.55, 0.80, 1.00)
        state_t1 = {"game_id": "dedup_1", "active": "A", "turn": 1, "remaining": 20, "prompt": "动物", "events": []}
        d1 = await pol.decide(state_t1, gen_fn, gen_many_fn, deadline=None)
        assert d1.action == "ask"
        assert len(captured_q_specs) == 1
        assert [s[2] for s in captured_q_specs[0]] == [0.55, 0.80, 1.00]
        assert all("已提问过的问题（严禁重复或同义改写）：" not in s[0] for s in captured_q_specs[0])

        # Turn with >12 asked questions -> injects only the last 12 verbatim joined by '；'
        events = []
        for i in range(1, 15):
            events.append({"turn": i, "team": "A" if i % 2 else "B", "action": "ask", "text": f"问题{i}吗？", "verdict": "no"})
        state_t2 = {"game_id": "dedup_2", "active": "A", "turn": 15, "remaining": 6, "prompt": "动物", "events": events}
        d2 = await pol.decide(state_t2, gen_fn, gen_many_fn, deadline=None)
        assert d2.action == "ask"
        assert len(captured_q_specs) == 2
        assert [s[2] for s in captured_q_specs[1]] == [0.55, 0.80, 1.00]
        expected_tail = "；".join(f"问题{i}吗？" for i in range(3, 15))
        expected_line = f"已提问过的问题（严禁重复或同义改写）：{expected_tail}"
        for prompt, max_tok, temp in captured_q_specs[1]:
            assert expected_line in prompt
            assert "问题1吗？；问题2吗？" not in prompt

    asyncio.run(check())


def test_adaptive_ef_policy_and_zero_guess_loss_metric():
    from harness.object_policy import ObjectPolicy
    from experiments.object20.run_student_gate4 import _summarize_group, _STRATEGY_TO_OBJECT_MODE, _ALL_STRATEGIES

    assert "Adaptive-EF" in _ALL_STRATEGIES
    assert _STRATEGY_TO_OBJECT_MODE["Adaptive-EF"] == "adaptive_ef"

    async def check():
        calls = 0

        async def mock_gen(prompt, max_tokens, temp):
            nonlocal calls
            calls += 1
            return "熊猫" if prompt.startswith("[GUESS]") else "它是哺乳动物吗？"

        pol = ObjectPolicy(mode="adaptive_ef")

        # 1. Non-aggressive (asker opponent): keeps exact entropy_first rule (asks when yes_count=2, remaining=14)
        st_asker = {
            "active": "A",
            "turn": 7,
            "remaining": 14,
            "prompt": "动物",
            "events": [
                {"turn": 1, "team": "A", "action": "ask", "text": "是生物吗？", "verdict": "yes"},
                {"turn": 2, "team": "B", "action": "ask", "text": "是动物吗？", "verdict": "yes"},
                {"turn": 3, "team": "A", "action": "ask", "text": "会飞吗？", "verdict": "no"},
                {"turn": 4, "team": "B", "action": "answer", "text": "猫", "verdict": "wrong"},
                {"turn": 5, "team": "A", "action": "ask", "text": "是水生的吗？", "verdict": "no"},
                {"turn": 6, "team": "B", "action": "ask", "text": "是植物吗？", "verdict": "no"},
            ],
        }
        d1 = await pol.decide(st_asker, mock_gen)
        assert d1.action == "ask"
        assert d1.diagnostics["adaptive_aggressive"] is False
        assert calls == 1

        # 2. Aggressive (2 consecutive opponent guesses) + yes_count >= 2 -> guesses early!
        st_aggr = {
            "active": "A",
            "turn": 7,
            "remaining": 14,
            "prompt": "动物",
            "events": [
                {"turn": 1, "team": "A", "action": "ask", "text": "是生物吗？", "verdict": "yes"},
                {"turn": 2, "team": "B", "action": "ask", "text": "是动物吗？", "verdict": "yes"},
                {"turn": 3, "team": "A", "action": "ask", "text": "会飞吗？", "verdict": "no"},
                {"turn": 4, "team": "B", "action": "answer", "text": "猫", "verdict": "wrong"},
                {"turn": 5, "team": "A", "action": "ask", "text": "是水生的吗？", "verdict": "no"},
                {"turn": 6, "team": "B", "action": "answer", "text": "狗", "verdict": "wrong"},
            ],
        }
        d2 = await pol.decide(st_aggr, mock_gen)
        assert d2.action == "answer"
        assert d2.diagnostics["adaptive_aggressive"] is True
        assert calls == 2

        # 3. Aggressive + turn >= 9 respects cooldown (last_own_guess_turn=7 -> diff=2 < 4 -> ask!)
        st_cooldown = {
            "active": "A",
            "turn": 9,
            "remaining": 12,
            "prompt": "动物",
            "events": [
                {"turn": 1, "team": "A", "action": "ask", "text": "是生物吗？", "verdict": "yes"},
                {"turn": 2, "team": "B", "action": "ask", "text": "是大型吗？", "verdict": "no"},
                {"turn": 4, "team": "B", "action": "answer", "text": "猫", "verdict": "wrong"},
                {"turn": 6, "team": "B", "action": "answer", "text": "狗", "verdict": "wrong"},
                {"turn": 7, "team": "A", "action": "answer", "text": "虎", "verdict": "wrong"},
                {"turn": 8, "team": "B", "action": "answer", "text": "狼", "verdict": "wrong"},
            ],
        }
        d3 = await pol.decide(st_cooldown, mock_gen)
        assert d3.action == "ask"
        assert d3.diagnostics["adaptive_aggressive"] is True
        assert d3.diagnostics["last_own_guess_turn"] == 7
        assert calls == 3

        # 4. _summarize_group records loss_with_zero_guesses
        summary = _summarize_group([
            {"outcome": "loss", "net_score": -25, "self_score": 0, "opp_score": 25, "turns": 8, "first_guess_turn": None, "student_guess_count": 0, "repeat_guess_count": 0, "opp_win_immediately_after_our_ask": True},
            {"outcome": "loss", "net_score": -25, "self_score": 0, "opp_score": 25, "turns": 10, "first_guess_turn": 7, "student_guess_count": 1, "repeat_guess_count": 0, "opp_win_immediately_after_our_ask": False},
            {"outcome": "win", "net_score": 25, "self_score": 25, "opp_score": 0, "turns": 9, "first_guess_turn": 9, "student_guess_count": 1, "repeat_guess_count": 0, "opp_win_immediately_after_our_ask": False},
        ])
        assert summary["loss_with_zero_guesses"] == 1

    asyncio.run(check())

