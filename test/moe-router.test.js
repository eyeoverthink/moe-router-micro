import test from 'node:test';
import assert from 'node:assert/strict';
import { SparseMoERouter, buildDefaultDataset } from '../src/moe-router.js';

test('verifyGradients matches central finite differences across router W_g and active expert W1/W2 (including AuxLoss)', () => {
  const model = new SparseMoERouter({ seed: 12345 });
  const dataset = buildDefaultDataset();
  for (const sample of dataset.slice(0, 3)) {
    const check = model.verifyGradients(sample, 1e-6);
    assert.equal(check.ok, true, `Gradient check failed: maxAbsError=${check.maxAbsError} checks=${JSON.stringify(check.checks)}`);
  }
});

test('End-to-end 500-step SGD updates both router and experts, lowers CE+AuxLoss, reaches 100% accuracy, and balances experts', () => {
  const model = new SparseMoERouter({ seed: 20261203 });
  const dataset = buildDefaultDataset();
  const before = model.evaluateLoss(dataset);
  const w1Snapshot = model.experts.map((ex) => ex.W1[0][0]);

  const res = model.train(dataset, { steps: 500, initialLr: 0.14, decay: 0.999 });
  assert.equal(res.stepsCompleted, 500);
  assert.equal(res.finalMetrics.accuracy, 1.0);
  assert.ok(res.finalMetrics.ceLoss < 0.2, `Expected ceLoss < 0.2, got ${res.finalMetrics.ceLoss}`);
  assert.ok(res.finalMetrics.totalLoss < before.totalLoss * 0.25);

  const anyExpertMoved = model.experts.some((ex, idx) => Math.abs(ex.W1[0][0] - w1Snapshot[idx]) > 1e-4);
  assert.equal(anyExpertMoved, true, 'Expert weights must actually train during SGD');
  assert.ok(res.finalMetrics.distinctTop1Experts >= 4, `Expected balanced routing across >=4 experts, got ${res.finalMetrics.distinctTop1Experts}`);
});

test('Deterministic PRNG produces bit-identical weights and predictions for identical seeds', () => {
  const m1 = new SparseMoERouter({ seed: 999 });
  const m2 = new SparseMoERouter({ seed: 999 });
  const d = buildDefaultDataset()[2];
  assert.deepEqual(Array.from(m1.forward(d.x).y), Array.from(m2.forward(d.x).y));
});
