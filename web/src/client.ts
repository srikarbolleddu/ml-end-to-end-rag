import {
  createRagHttpClient,
  createRagReplayClient,
  type RagFixture,
  type RagLabClient,
} from "@srikarbolleddu/ml-demo-kit";

const apiUrl = import.meta.env.VITE_DEMO_API_URL as string | undefined;

/** The live API when configured at build time; otherwise responses recorded from it. */
export const isLive = Boolean(apiUrl);

/** The recorded fixture is ~600 KB, so it loads only in replay mode, on first use. */
function lazyReplayClient(): RagLabClient {
  let replay: Promise<RagLabClient> | undefined;
  const get = () =>
    (replay ??= import("./fixture.json").then((m) =>
      createRagReplayClient(m.default as unknown as RagFixture, 300),
    ));
  return {
    schema: () => get().then((c) => c.schema()),
    samples: () => get().then((c) => c.samples()),
    upload: (file) => get().then((c) => c.upload(file)),
    testset: (id) => get().then((c) => c.testset(id)),
    evaluate: (id, config, i, generate) => get().then((c) => c.evaluate(id, config, i, generate)),
    ask: (id, config, q) => get().then((c) => c.ask(id, config, q)),
    remove: (id) => get().then((c) => c.remove(id)),
  };
}

export const client: RagLabClient = apiUrl ? createRagHttpClient(apiUrl) : lazyReplayClient();
