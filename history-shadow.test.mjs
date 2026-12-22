import assert from "node:assert/strict";
import test from "node:test";
import { historyShadow } from "./history-shadow.mjs";
import router from "./index.cjs";

test("a numeric observation can abstain or advise without changing the actual session", async () => {
  const conversation = [{role:"user", content:"Fix the test"}];
  const session = "isolation";
  const before = await router.selectAuto(conversation, "openai_chat", session, "balanced");
  for (const [wire, tier, reason] of [
    [[1,2,0,0,0,0],null,"cold"],
    [[1,2,2,0,1,2],null,"cold"],
    [[1,2,3,0,1,1],"standard","retain"],
    [[1,2,3,0,2,1],"frontier","retain"],
    [[1,2,3,0,1,2],"frontier","switch"],
    [[1,2,3,0,2,2],"standard","switch"],
    [[1,2,998,1,2,1],null,"incomplete"],
    [[1,0,3,0,2,1],null,"restricted"],
    [[1,1,3,0,1,2],null,"restricted"],
  ]) {
    const frozen = Object.freeze(wire);
    const answer = historyShadow(frozen);
    assert.deepEqual(answer,{tier,reason});
    assert.deepEqual(historyShadow(JSON.parse(JSON.stringify(frozen))),answer);
    assert.deepEqual(await router.selectAuto(conversation, "openai_chat", session, "balanced"),before);
  }
});

test("extra data, holes, non-numeric evidence, invalid ranges and inconsistent observations never advise", () => {
  const malformed = [1,2,3,0,1,"sensitive text"];
  malformed.toJSON = () => { throw Error("Unexpected serialization"); };
  const circular = [1,2,3,0,1];
  circular.push(circular);
  for (const body of [
    undefined, null, {}, "secret", false, [], malformed, circular,
    [1,2,3,0,1,0], [0,2,3,0,1,2], [1,2,NaN,0,1,2], [1,2,3n,0,1,2],
    [1,2,3,,1,2], [1,2,3.5,0,1,1], [1,2,3,-1,1,1], [1,2,2**32,0,1,1],
    [1,2,2**32-1,1,2,1], [1,2,3,0,1,1,0], [1,2,3,0,1], [1,2,0,0,1,1],
  ]) {
    assert.deepEqual(historyShadow(body),{tier:null,reason:"invalid"});
  }
});
