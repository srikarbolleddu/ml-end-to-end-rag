import { RagLabDemo } from "@srikarbolleddu/ml-demo-kit";
import { client, isLive } from "./client";

const CASE_STUDY = "https://srikarbolleddu.com/projects/end-to-end-rag";
const REPO = "https://github.com/srikarbolleddu/ml-end-to-end-rag";

export function App() {
  return (
    <div className="page">
      <nav className="topbar" aria-label="Site">
        <a href={CASE_STUDY}>← Back to the case study</a>
        <a href={REPO} target="_blank" rel="noopener noreferrer">
          View code <span aria-hidden="true">↗</span>
          <span className="visually-hidden"> (opens in a new tab)</span>
        </a>
      </nav>

      <header className="intro">
        <p className="eyebrow">Live demo · Retrieval-augmented generation</p>
        <h1>End-to-end RAG lab</h1>
        <p>
          Pick a document, choose how it is chunked, embedded, stored and searched, and measure
          the result. Twelve RAG techniques, from plain vector search to agentic retrieval, run
          against five vector databases. Every run is scored on whether the right passage came
          back, how high it ranked, and whether the answer stuck to it.
        </p>
      </header>

      {!isLive && (
        <p className="notice" role="note">
          Showing responses recorded from the service. The live lab isn&apos;t connected yet, so
          uploads are off and only the recorded options replay.
        </p>
      )}

      <section aria-labelledby="try" className="section">
        <h2 id="try">Try it</h2>
        <RagLabDemo client={client} />
      </section>

      <footer className="footer">
        <p>
          Sample documents are public domain: the U.S. Constitution (Project Gutenberg #5), NIST AI
          100-1 (the AI Risk Management Framework, a U.S. government work) and chapters I-VI of
          Alice&apos;s Adventures in Wonderland (Project Gutenberg #11).
        </p>
        <p>
          Uploaded documents are deleted after an hour and are never used for anything else. Don&apos;t
          upload anything private.
        </p>
      </footer>
    </div>
  );
}
