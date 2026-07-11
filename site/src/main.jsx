import React from 'react';
import { createRoot } from 'react-dom/client';
import { Database, FileSearch, GitBranch, Layers, Link2, Search, ShieldCheck, Terminal } from 'lucide-react';
import './styles.css';

const implemented = [
  ['PDF intake', 'SHA-256 document IDs, duplicate detection, Bronze storage'],
  ['Artifact extraction', 'Text, links, URLs, DOIs, emails, images, thumbnails, table candidates'],
  ['Canonical storage', 'Silver JSON plus Gold SQLite for documents, artifacts, links, edges, chunks'],
  ['Chunking', 'Deterministic parent-child chunks with breadcrumb context'],
  ['Retrieval', 'SQLite FTS5 BM25, dense fallback, optional Qwen/Ollama embeddings, RRF fusion'],
  ['Answers', 'Reranking fallback, optional Ollama generation, evidence IDs, citation validation'],
  ['Evaluation', 'Recall@5, MRR@10, citation validity report script'],
  ['Deployment package', 'Streamlit local app, Dockerfile, requirements, setup scripts'],
];

const gaps = [
  'Public Python app hosting still requires a Streamlit/Hugging Face/Render/Railway account.',
  'Docling, RapidOCR, Ollama, and Qwen models are optional local installs, not bundled into this static public page.',
  'The labelled 24-question evaluation set needs real PDFs and expected chunk IDs for meaningful final scores.',
];

function App() {
  return (
    <main>
      <section className="hero">
        <div className="heroText">
          <p className="eyebrow">Local PDF RAG Project</p>
          <h1>Artifact-Aware Citation-First Document RAG</h1>
          <p className="lead">
            A Streamlit/Python system that turns PDFs into provenance-preserving artifacts, retrieves
            evidence with hybrid search, and answers with validated citations.
          </p>
          <div className="actions">
            <a href="#architecture">Architecture</a>
            <a href="#run">Run Locally</a>
          </div>
        </div>
        <div className="pipeline" aria-label="Pipeline">
          <Step icon={<FileSearch />} title="PDFs" text="Uploaded documents" />
          <Step icon={<Layers />} title="Artifacts" text="Text, links, tables, images" />
          <Step icon={<Database />} title="SQLite" text="Provenance storage" />
          <Step icon={<Search />} title="Hybrid Search" text="BM25 + dense + RRF" />
          <Step icon={<ShieldCheck />} title="Citations" text="Validated evidence IDs" />
        </div>
      </section>

      <section id="architecture" className="band">
        <h2>What The App Does</h2>
        <div className="grid">
          {implemented.map(([title, text], index) => (
            <article key={title}>
              <span>{index + 1}</span>
              <h3>{title}</h3>
              <p>{text}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="split">
        <div>
          <h2>Storage Design</h2>
          <p>
            The project uses a Bronze/Silver/Gold layout. Original PDFs stay unchanged, canonical
            artifacts are saved as JSON, and searchable metadata is stored in SQLite.
          </p>
          <ul>
            <li><Database size={18} /> SQLite tables: documents, artifacts, links, edges, chunks</li>
            <li><Link2 size={18} /> Links and citations are evidence artifacts, not discarded text</li>
            <li><GitBranch size={18} /> Similarity is kept separate from factual relationships</li>
          </ul>
        </div>
        <div className="diagram">
          <div>PDF Batch</div>
          <div>Artifact Extraction</div>
          <div>Canonical JSON + SQLite</div>
          <div>Parent-Child Chunking</div>
          <div>Hybrid Retrieval + Rerank</div>
          <div>Grounded Answer [E1]</div>
        </div>
      </section>

      <section id="run" className="band">
        <h2>Run The Full App</h2>
        <p>
          This public page is static. The actual PDF-processing app is the Streamlit project in the
          repository folder and runs as a Python service.
        </p>
        <pre><code>{`python -m venv .venv
.\\.venv\\Scripts\\python -m pip install -r requirements.txt
$env:PYTHONPATH='src'
python -m streamlit run app.py --server.port 8501`}</code></pre>
        <p className="note">
          Optional model upgrades: <code>ollama pull qwen3-embedding:0.6b</code> and <code>ollama pull qwen3.5:2b</code>.
        </p>
      </section>

      <section className="split">
        <div>
          <h2>Deployment Status</h2>
          <p>
            The project is packaged for free Python hosting via Streamlit Community Cloud, Hugging
            Face Spaces, Render, Railway, or Docker-capable infrastructure.
          </p>
        </div>
        <div className="status">
          <h3>Still Needs Account-Based Hosting</h3>
          {gaps.map((gap) => <p key={gap}>{gap}</p>)}
        </div>
      </section>
    </main>
  );
}

function Step({ icon, title, text }) {
  return (
    <div className="step">
      {icon}
      <strong>{title}</strong>
      <span>{text}</span>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
