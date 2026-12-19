import { HumanMessage } from '@langchain/core/messages';
import { EModelEndpoint, parseCompactConvo } from 'librechat-data-provider';
import type { ConverseStreamCommandInput } from '@aws-sdk/client-bedrock-runtime';
import type { Agent, TConversation } from 'librechat-data-provider';
import type { InitializeAgentDbMethods, InitializeAgentParams } from '../initialize';
import type { LoadAgentDeps } from '../load';
import { initializeAgent } from '../initialize';
import { loadEphemeralAgent } from '../load';
import { loadAddedAgent } from '../added';
import { createRun } from '../run';

jest.mock('@librechat/data-schemas', () => ({
  ...jest.requireActual('@librechat/data-schemas'),
  logger: { debug: jest.fn(), warn: jest.fn(), error: jest.fn(), info: jest.fn() },
}));

/**
 * Custom Instructions must reach the Bedrock Converse `system` array whichever conversation
 * field carries them. Only the AWS transport is replaced; the loaders, initialization, run graph
 * and Bedrock converter are the real ones.
 */
const endpoint = EModelEndpoint.bedrock;
const marker = 'BEDROCK_INSTRUCTIONS_FIXTURE';
const deps: LoadAgentDeps = {
  getAgent: async () => null,
  getMCPServerTools: async () => null,
};
const db = {
  getFiles: async () => [],
  getConvoFiles: async () => [],
  getProjectFiles: async () => [],
  getToolFilesByIds: async () => [],
  getUserKeyValues: async () => [],
  getUserKey: async () => null,
  recordFilesUsage: async () => {},
} as unknown as InitializeAgentDbMethods;

async function* reply(): AsyncGenerator<Record<string, unknown>> {
  yield { messageStart: { role: 'assistant' } };
  yield { contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'ok' } } };
  yield { contentBlockStop: { contentBlockIndex: 0 } };
  yield { messageStop: { stopReason: 'end_turn' } };
  yield { metadata: { usage: { inputTokens: 8, outputTokens: 1, totalTokens: 9 } } };
}

async function sentRequest(
  model: string,
  pane: 'primary' | 'added',
  field: 'system' | 'promptPrefix',
): Promise<ConverseStreamCommandInput> {
  const body = { endpoint, model, region: 'us-east-2', maxTokens: 1024, [field]: marker };
  const req = { body, user: { id: 'user123' }, config: { endpoints: { bedrock: {} } } };
  const conversation = body as unknown as TConversation;
  const parameters = parseCompactConvo({
    endpoint,
    conversation,
  }) as unknown as Agent['model_parameters'];
  const agent =
    pane === 'primary'
      ? await loadEphemeralAgent(
          {
            req: req as unknown as Parameters<typeof loadEphemeralAgent>[0]['req'],
            endpoint,
            model_parameters: parameters,
          },
          deps,
        )
      : await loadAddedAgent(
          { req: req as unknown as Parameters<typeof loadAddedAgent>[0]['req'], conversation },
          deps,
        );
  expect(agent).not.toBeNull();

  const initialized = await initializeAgent(
    {
      req: req as unknown as InitializeAgentParams['req'],
      res: {} as InitializeAgentParams['res'],
      agent: agent as Agent,
      allowedProviders: new Set([endpoint]),
      isInitialAgent: pane === 'primary',
      endpointOption: { endpoint, model_parameters: parameters },
      loadTools: async () => ({ tools: [], toolContextMap: {} }),
    },
    db,
  );

  const sent: ConverseStreamCommandInput[] = [];
  const client = {
    send: async (command: { input: ConverseStreamCommandInput }) => {
      sent.push(command.input);
      return { stream: reply(), $metadata: {} };
    },
  };
  Object.assign(initialized.model_parameters, { client });

  const messages = [new HumanMessage('Give a brief greeting.')];
  const signal = AbortSignal.timeout(10000);
  const run = await createRun({ agents: [initialized], signal, messages, streaming: true });
  await run.processStream(
    { messages },
    { version: 'v2', signal, configurable: { thread_id: `${model}-${pane}-${field}` } },
  );
  expect(sent).toHaveLength(1);
  return sent[0];
}

const cases = ['global.anthropic.claude-sonnet-5-5', 'moonshot.kimi-k2-thinking'].flatMap((model) =>
  (['primary', 'added'] as const).flatMap((pane) =>
    (['system', 'promptPrefix'] as const).map((field) => [model, pane, field] as const),
  ),
);

describe('Bedrock Custom Instructions at the Converse request', () => {
  it.each(cases)('%s %s pane sends `%s` once as a system message', async (model, pane, field) => {
    const request = await sentRequest(model, pane, field);

    const systemText = (request.system ?? []).map((block) => block.text ?? '').join('\n');
    expect(systemText.split(marker)).toHaveLength(2);
    expect(JSON.stringify(request.messages)).not.toContain(marker);
    expect(JSON.stringify(request.messages)).toContain('Give a brief greeting.');
    expect(JSON.stringify(request.additionalModelRequestFields ?? {})).not.toContain(marker);
  });
});
