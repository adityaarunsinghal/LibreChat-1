import { EModelEndpoint, parseEphemeralAgentId } from 'librechat-data-provider';
import type { Agent } from 'librechat-data-provider';
import type { LoadAgentDeps } from './load';
import {
  loadAgent,
  loadEphemeralAgent,
  withoutDisabledCopy,
  createMarketplaceAwareAgentLoader,
} from './load';
import { loadAddedAgent } from './added';
import { resolveSender } from './sender';

const deps: LoadAgentDeps = {
  getAgent: async () => null,
  getMCPServerTools: async () => null,
};

const baseReq = {
  user: { id: 'user-1' },
  config: {
    modelSpecs: { list: [{ name: 'my-opus-spec', label: 'Spec Label' }] },
  },
  body: {},
} as unknown as Parameters<typeof loadEphemeralAgent>[0]['req'];

describe('primary Bedrock custom instructions', () => {
  const system = '  Write for {{current_user}}.\n';
  const promptPrefix = '  Use the existing prefix.\n';
  it.each([
    [{ system }, system],
    [{ promptPrefix }, promptPrefix],
    [{ system, promptPrefix }, promptPrefix],
    [{ system, promptPrefix: ' \n' }, system],
    [{ system: ' \n' }, undefined],
    [{ system: '' }, undefined],
  ] as const)('consumes the effective flat instruction from %j', async (fields, expected) => {
    const settings = Object.freeze({ model: 'moonshotai.kimi-k2.5', temperature: 0.4, ...fields });
    const agent = await loadEphemeralAgent(
      { req: baseReq, endpoint: EModelEndpoint.bedrock, model_parameters: settings },
      deps,
    );

    expect(agent?.instructions).toBe(expected);
    expect(agent?.model_parameters).toEqual({ temperature: 0.4 });
  });

  it('respects an enforced Bedrock preset with no instructions', async () => {
    const model = 'moonshotai.kimi-k2.5';
    const spec = {
      name: 'locked',
      label: 'Locked',
      preset: { endpoint: EModelEndpoint.bedrock, model },
    };
    const req = {
      ...baseReq,
      config: { ...baseReq.config!, modelSpecs: { enforce: true, list: [spec] } },
      body: { promptPrefix: 'Unselected request value' },
    };
    const agent = await loadEphemeralAgent(
      { req, spec: spec.name, endpoint: EModelEndpoint.bedrock, model_parameters: { model } },
      deps,
    );
    expect(agent?.instructions).toBeUndefined();
  });

  it('ignores a system field inside additional model request fields', async () => {
    const settings = { model: 'moonshotai.kimi-k2.5', additionalModelRequestFields: { system } };
    const agent = await loadEphemeralAgent(
      { req: baseReq, endpoint: EModelEndpoint.bedrock, model_parameters: settings },
      deps,
    );
    expect(agent?.instructions).toBeUndefined();
  });

  it('keeps a custom endpoint on its existing request prefix path', async () => {
    const agent = await loadEphemeralAgent(
      {
        req: { ...baseReq, body: { promptPrefix } },
        endpoint: 'Custom endpoint',
        model_parameters: { model: 'model', system },
      },
      deps,
    );
    expect(agent?.instructions).toBe(promptPrefix);
    expect(agent?.model_parameters).toEqual({ system });
  });

  it("keeps a saved Bedrock agent's own instructions and linked prompt", async () => {
    const saved = {
      id: 'agent_saved',
      provider: EModelEndpoint.bedrock,
      instructions: 'Saved instructions',
      instructionsPrompt: {
        source: 'native',
        groupId: 'linked',
        selection: { type: 'production' },
      },
    } as Agent;
    const agent = await loadAgent(
      {
        req: baseReq,
        endpoint: EModelEndpoint.agents,
        agent_id: saved.id,
        model_parameters: { system },
      },
      { ...deps, getAgent: async () => saved },
    );
    expect(agent?.instructions).toBe(saved.instructions);
    expect(agent?.instructionsPrompt).toBe(saved.instructionsPrompt);
  });
});

async function idFor(modelParameters: Record<string, unknown>) {
  const agent = await loadEphemeralAgent(
    {
      req: baseReq,
      spec: 'my-opus-spec',
      endpoint: 'my-custom-endpoint',
      model_parameters: modelParameters as never,
    },
    deps,
  );
  return agent?.id;
}

/**
 * Documents the #14253 Bug 2 mechanism: the ephemeral agent id (LangGraph node /
 * HITL checkpoint namespace) is derived from `sender = modelLabel ?? modelSpec.label`.
 * When the resume drops `modelLabel`, the id drifts and the paused checkpoint can't be
 * re-entered. The fix keeps `modelLabel` across resume (RESUME_CONTEXT_KEYS), so the
 * original and resumed ids stay equal.
 */
describe('loadEphemeralAgent ephemeral id stability (#14253 Bug 2)', () => {
  test('id changes when modelLabel is lost vs preserved', async () => {
    const withLabel = await idFor({ model: 'claude-opus-4', modelLabel: 'My Opus' });
    const withoutLabel = await idFor({ model: 'claude-opus-4' });
    expect(withLabel).toBeTruthy();
    expect(withoutLabel).toBeTruthy();
    // Original turn (has modelLabel) vs a resume that dropped it → different namespace.
    expect(withLabel).not.toEqual(withoutLabel);
  });

  test('id is stable when modelLabel is preserved across turns', async () => {
    const a = await idFor({ model: 'claude-opus-4', modelLabel: 'My Opus' });
    const b = await idFor({ model: 'claude-opus-4', modelLabel: 'My Opus' });
    expect(a).toEqual(b);
  });
});

/** Custom endpoints carry their configured name in `endpoint` at runtime,
 *  which `TEndpointOption` types as `EModelEndpoint`. */
const customEndpointOption = {
  endpoint: 'my-custom-endpoint' as EModelEndpoint,
  model: 'claude-opus-4',
};

describe('loadEphemeralAgent → resolveSender parity', () => {
  test('the persisted sender matches the spec label encoded into the agent id', async () => {
    const agent = await loadEphemeralAgent(
      {
        req: baseReq,
        spec: 'my-opus-spec',
        endpoint: 'my-custom-endpoint',
        model_parameters: { model: 'claude-opus-4' } as never,
      },
      deps,
    );
    expect(agent?.id).toBeTruthy();
    const sender = resolveSender({
      agent: { id: agent?.id },
      specLabel: 'Spec Label',
      endpointOption: customEndpointOption,
    });
    expect(sender).toBe('Spec Label');
    expect(sender).toBe(parseEphemeralAgentId(agent?.id ?? '')?.sender);
  });

  test('a user modelLabel wins over the spec label in the persisted sender', async () => {
    const agent = await loadEphemeralAgent(
      {
        req: baseReq,
        spec: 'my-opus-spec',
        endpoint: 'my-custom-endpoint',
        model_parameters: { model: 'claude-opus-4', modelLabel: 'My Opus' } as never,
      },
      deps,
    );
    const sender = resolveSender({
      agent: { id: agent?.id },
      specLabel: 'Spec Label',
      endpointOption: { ...customEndpointOption, modelLabel: 'My Opus' },
    });
    expect(sender).toBe('My Opus');
    expect(sender).toBe(parseEphemeralAgentId(agent?.id ?? '')?.sender);
  });
});

describe('disabled Marketplace copies', () => {
  const disabled = { id: 'agent_copy', marketplace: { disabled: true } };
  const live = { id: 'agent_live', marketplace: { disabled: false } };

  it('are treated as not found by every agent load path', async () => {
    const req = { user: { id: 'user-1' }, config: {}, body: {} } as never;
    const getAgent = (async ({ id }: { id: string }) =>
      id === disabled.id ? { ...disabled } : { ...live }) as unknown as LoadAgentDeps['getAgent'];
    const loaded = { ...deps, getAgent };
    expect(await loadAgent({ req, agent_id: disabled.id } as never, loaded)).toBeNull();
    expect(
      await loadAddedAgent(
        { req, conversation: { agent_id: disabled.id } } as never,
        loaded as never,
      ),
    ).toBeNull();
    expect(withoutDisabledCopy(disabled)).toBeNull();
    expect(await loadAgent({ req, agent_id: live.id } as never, loaded)).toMatchObject({
      id: live.id,
    });
  });

  it('wraps a getAgent lookup so a disabled copy resolves to null', async () => {
    const getAgent = createMarketplaceAwareAgentLoader(async ({ id }: { id: string }) =>
      id === disabled.id ? disabled : live,
    );
    expect(await getAgent({ id: disabled.id })).toBeNull();
    expect(await getAgent({ id: live.id })).toBe(live);
  });
});
