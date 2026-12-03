"""One-hot SC-WNPG and COLD for the finite two-call simulator.

Independent Monte Carlo replications are batched across axis 0. Only sample()
and final_metrics() access the true kernel or reward matrix.
"""
import numpy as np

from world import evaluate


def masked_softmax(logits, mask):
    logits = np.where(mask, logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


class Learner:
    """Batched learners with independent samples, controllers and count tables."""
    def __init__(self, world, method, seeds, horizon, beta, step_size):
        if world.system != 'network' or method not in ('SC-WNPG','SC-local','SC-no-price','COLD'):
            raise ValueError("Learner supports the small-model network and the four specified methods")
        self.world = world
        self.method, self.horizon = method, horizon
        self.beta, self.step_size = beta, step_size
        self.V = 10.0
        self.C0 = 1.
        # Each trajectory includes one submission and at most two small
        # calls, with at most one paid transfer.
        self.C1 = 1. + 2 * .45 + world.price
        self.B0 = 1. + world.C.max() * (
            2. / self.C0 + (self.C1-self.C0) / self.V *
            np.ceil(self.V/self.C0 * (1/self.C0-1/self.C1)))
        n = len(seeds)
        self.rows = np.arange(n)
        self.stage = np.array([t for t, _, _ in world.states])
        self.layers = [np.flatnonzero(self.stage == h) for h in range(world.horizon)]
        shape = (n, world.n_types, world.n_states, world.n_actions)
        self.count = np.zeros(shape)
        self.rsum = np.zeros(shape)
        self.csum = np.zeros(shape)
        self.next_count = np.zeros(shape + (world.n_states + 1,))
        self.logits = np.zeros(shape)
        self.frozen_count = np.zeros(shape)
        self.logdet = np.zeros((n, world.n_types, world.horizon))
        self.frozen_logdet = self.logdet.copy()
        self.queue = np.zeros((n, world.n_types if method == 'SC-local' else 1))
        self.gamma = np.full_like(self.queue, 1/self.C1)
        self.reward_sum = np.zeros(n)
        self.cost_sum = np.zeros(n)
        # Reusing one independent random tape per seed across algorithms pairs
        # the task, action, transition and reward uniforms (including after stop).
        self.uniforms = np.stack([np.random.default_rng(seed).random(
            (horizon, 1 + 3*world.horizon)) for seed in seeds])

    def plan(self, types):
        """Policy and critic computed strictly from observations before this task."""
        ix = (self.rows, types)
        count = self.count[ix]
        next_count = self.next_count[ix]
        inv = 1 / (1 + count)
        ctrl = types if self.method == 'SC-local' else np.zeros_like(types)
        z = self.queue[self.rows, ctrl]
        g = self.gamma[self.rows, ctrl]
        q = z / self.V if self.method != 'SC-no-price' else np.zeros_like(z)
        w = 1 / (self.C1 * g)
        shape = (len(types), self.world.n_states + 1)
        if self.method == 'COLD':
            # Finite episodic version: zero physical costs after submission.
            rv, cv = np.zeros(shape), np.zeros(shape)
            policy = np.zeros_like(count)
            for h in reversed(range(self.world.horizon)):
                layer = self.layers[h]
                nc = next_count[:, layer]
                ir = inv[:, layer]
                width = self.beta * np.sqrt(ir)
                future_r = np.einsum('bsaj,bj->bsa', nc, rv)
                future_c = np.einsum('bsaj,bj->bsa', nc, cv)
                qr = np.clip(ir*(self.rsum[ix][:, layer] + future_r) + width,
                             0, self.world.horizon-h)
                qc = np.clip(ir*(self.csum[ix][:, layer] + future_c) - width,
                             0, (self.world.horizon-h)*self.world.C.max())
                pi = masked_softmax(self.step_size * (qr - q[:,None,None]*qc),
                                    self.world.mask[layer])
                policy[:, layer] = pi
                rv[:, layer] = (pi*qr).sum(-1)
                cv[:, layer] = (pi*qc).sum(-1)
            return policy, None, rv[:, 0], cv[:, 0], ctrl

        changed = ((self.logdet[ix] - self.frozen_logdet[ix]) >= np.log(2)-1e-12).any(axis=1)
        resets = (self.rows[changed], types[changed])
        self.frozen_logdet[resets] = self.logdet[resets]
        self.frozen_count[resets] = count[changed]
        self.logits[resets] = 0.
        width = (1 + self.frozen_count[ix]) ** -.5
        beta_w = 4*self.beta*np.log(np.e*self.horizon)
        shrink = 1 / (1 + np.exp(beta_w*width - np.log(self.horizon)))
        policy = masked_softmax(self.logits[ix], self.world.mask)
        scale = w / self.B0
        # One-hot basis spans the known shift; only r and c are regressed.
        loss = scale[:,None,None] * (1 - self.rsum[ix]*inv + q[:,None,None]*self.csum[ix]*inv)
        value = np.zeros(shape)
        critic = np.zeros_like(count)
        for h in reversed(range(self.world.horizon)):
            layer = self.layers[h]
            value[:, -1] = (self.world.horizon-h-1) * scale  # known padding
            future = np.einsum('bsaj,bj->bsa', next_count[:, layer], value)
            Q = shrink[:, layer]*(loss[:, layer] + inv[:, layer]*future - self.beta*width[:, layer])
            critic[:, layer] = Q
            value[:, layer] = (policy[:,layer]*Q).sum(-1)
        return policy, critic, None, None, ctrl

    def sample(self, types, policy, tape):
        world = self.world
        state = np.zeros_like(types)
        rewards, costs = np.zeros(len(types)), np.zeros(len(types))
        trace = []
        for h in range(world.horizon):
            rows = self.rows[state >= 0]
            if not len(rows):
                break
            m, s = types[rows], state[rows]
            probs = policy[rows,s]
            u = tape[rows,1+3*h]
            a = (probs.cumsum(-1) <= u[:,None]).sum(-1).clip(max=world.n_actions-1)
            if not world.mask[s,a].all():
                raise ValueError("Sampled an infeasible action")
            reward = (tape[rows,2+3*h] < world.R[m,s,a]).astype(float)
            cost = world.C[s,a]
            submit = a == 0
            sp = np.full(len(a), -1)
            p = world.P[m[~submit], s[~submit], a[~submit]]
            sp[~submit] = (p.cumsum(-1) <= tape[rows[~submit],3+3*h,None]).sum(-1)
            state[rows] = sp
            rewards[rows] += reward
            costs[rows] += cost
            trace.append((h,(rows,m,s,a),reward,cost,sp))
        if np.any(state >= 0):
            raise AssertionError("Horizon exhausted without submission")
        return rewards, costs, trace

    def update(self, k):
        tape = self.uniforms[:,k]
        types = (self.world.probs.cumsum() <= tape[:,0,None]).sum(-1)
        policy, critic, model_r, model_c, ctrl = self.plan(types)
        reward, cost, trace = self.sample(types, policy, tape)
        self.reward_sum += reward
        self.cost_sum += cost
        if critic is not None:
            self.logits[self.rows,types] -= self.step_size * critic
        ci = (self.rows, ctrl)
        old_g, z = self.gamma[ci], self.queue[ci]
        R = model_r if self.method == 'COLD' else reward
        C = model_c if self.method == 'COLD' else cost
        g = np.clip(old_g + (self.V*R-z*C)/(self.V**2*old_g),1/self.C1,1/self.C0)
        self.gamma[ci] = g
        self.queue[ci] = np.maximum(z+C-1/g, 0.)
        for h, ix, r, c, sp in trace:
            self.logdet[ix[0],ix[1],h] += np.log1p(1/(1+self.count[ix]))
            self.count[ix] += 1
            self.rsum[ix] += r
            self.csum[ix] += c
            self.next_count[ix+(sp,)] += 1

    def final_metrics(self):
        # Evaluate each possible type's next deployable policy. Applying a
        # pending reset now or at that type's next visit is equivalent.
        policies = np.stack([self.plan(np.full(len(self.rows), m))[0]
                             for m in range(self.world.n_types)],axis=1)
        return [evaluate(self.world, p) for p in policies]
