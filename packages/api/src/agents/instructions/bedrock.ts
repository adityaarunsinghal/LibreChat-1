import { EModelEndpoint } from 'librechat-data-provider';

type InstructionFields = { promptPrefix?: unknown; system?: unknown };

/** Both flat Bedrock fields supply the same instruction. Preserve the authored whitespace. */
export function getBedrockInstructions({
  promptPrefix,
  system,
}: InstructionFields): string | undefined {
  if (typeof promptPrefix === 'string' && promptPrefix.trim() !== '') {
    return promptPrefix;
  }
  if (typeof system === 'string' && system.trim() !== '') {
    return system;
  }
}

/** Consume the prompt from the loader's private copy of the model parameters. */
export function takeEphemeralInstructions(
  parameters: InstructionFields,
  {
    endpoint,
    fallback,
    legacyBedrockResume,
  }: { endpoint: string; fallback?: string; legacyBedrockResume: boolean },
): string | undefined {
  const { promptPrefix, system } = parameters;
  delete parameters.promptPrefix;
  if (endpoint === EModelEndpoint.bedrock) {
    delete parameters.system;
    if (!legacyBedrockResume) {
      return getBedrockInstructions({ promptPrefix, system });
    }
  }
  return typeof promptPrefix === 'string' ? promptPrefix : fallback;
}
