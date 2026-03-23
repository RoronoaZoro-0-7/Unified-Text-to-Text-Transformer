"use client";

import { FormEvent, useMemo, useRef, useState } from "react";
import {
  motion,
  useMotionValue,
  useSpring,
  useTransform,
  useInView,
} from "framer-motion";

type Task = "translation" | "summarization" | "question_answering";

type ApiResponse = {
  task: Task;
  prompt: string;
  output: string;
  model_name: string;
};

type StageTheme = "data" | "prep" | "model" | "train" | "eval" | "serve";

type PipelineStage = {
  id: string;
  step: string;
  badge: string;
  title: string;
  text: string;
  detail: string;
  chips: string[];
  theme: StageTheme;
  featured?: boolean;
};

const taskMeta: Record<
  Task,
  {
    label: string;
    description: string;
    inputLabel: string;
    placeholder: string;
    contextLabel?: string;
    contextPlaceholder?: string;
  }
> = {
  translation: {
    label: "Translate",
    description: "English to French translation using your trained multitask transformer.",
    inputLabel: "English text",
    placeholder: "Type an English sentence to translate into French...",
  },
  summarization: {
    label: "Summarize",
    description: "Condense a paragraph or article into a shorter answer.",
    inputLabel: "Article or paragraph",
    placeholder: "Paste a long article, notes, or paragraph to summarize...",
  },
  question_answering: {
    label: "Question Answering",
    description: "Ask a question and provide the supporting context.",
    inputLabel: "Question",
    placeholder: "Ask something about the context...",
    contextLabel: "Context",
    contextPlaceholder: "Paste the passage or context your question refers to...",
  },
};

const examples: Record<Task, string> = {
  translation: "The weather is beautiful today and I want to go for a walk.",
  summarization:
    "Large language models can solve multiple language tasks, but deployment often requires separate frontend and backend layers. A clean product experience depends on packaging inference, latency handling, and an understandable interface.",
  question_answering: "What does the passage say is required for deployment?",
};

const defaultContext =
  "Large language models can solve multiple language tasks, but deployment often requires separate frontend and backend layers. A clean product experience depends on packaging inference, latency handling, and an understandable interface.";

const architectureStages: PipelineStage[] = [
  {
    id: "stage-ingestion",
    step: "01",
    badge: "Data ingestion",
    title: "Load Multiple Datasets",
    text: "The project starts by bringing in OPUS Books for translation, CNN/DailyMail for summarization, and SQuAD for question answering.",
    detail:
      "Each dataset is shuffled and subsetted first so experiments remain feasible under limited compute.",
    chips: ["OPUS Books", "CNN/DailyMail", "SQuAD"],
    theme: "data",
  },
  {
    id: "stage-format",
    step: "02",
    badge: "T5 formatting",
    title: "Convert Everything To Text-To-Text",
    text: "Every task is rewritten into a shared text interface so one model can solve multiple problems with prompt prefixes.",
    detail:
      "Examples become prompts like translate English to French, summarize, and question plus context.",
    chips: ["task prefixes", "shared interface", "T5-style"],
    theme: "prep",
  },
  {
    id: "stage-clean",
    step: "03",
    badge: "Cleaning",
    title: "Filter Bad Or Empty Samples",
    text: "Invalid QA rows, empty strings, and unusable entries are removed before tokenization to keep training stable.",
    detail:
      "This protects the pipeline from silent runtime issues and mismatched training examples.",
    chips: ["empty checks", "QA validation", "string safety"],
    theme: "prep",
  },
  {
    id: "stage-tokenize",
    step: "04",
    badge: "Tokenizer",
    title: "Tokenize With T5-Small",
    text: "The tokenizer converts raw text into token IDs and masks so both source and target sequences can be processed numerically.",
    detail:
      "The notebook uses AutoTokenizer.from_pretrained('t5-small') to produce input_ids, attention_mask, and target token IDs.",
    chips: ["input_ids", "attention_mask", "target_ids"],
    theme: "prep",
  },
  {
    id: "stage-dataset",
    step: "05",
    badge: "Dataset prep",
    title: "Merge Tasks And Build Dataloader",
    text: "After tokenization, all tasks are merged, converted to tensors, and loaded into batches so the model sees mixed objectives.",
    detail:
      "This is where the project becomes a genuine multi-task training pipeline instead of separate task-specific flows.",
    chips: ["merged dataset", "torch tensors", "DataLoader"],
    theme: "prep",
  },
  {
    id: "stage-architecture",
    step: "06",
    badge: "Core model",
    title: "Build Transformer From Scratch",
    text: "The central engineering work is the custom encoder-decoder transformer with embeddings, attention blocks, and feed-forward layers.",
    detail:
      "Encoder layers model the source sequence while decoder layers combine masked self-attention with cross-attention over encoder output.",
    chips: ["embeddings", "encoder", "decoder"],
    theme: "model",
    featured: true,
  },
  {
    id: "stage-masking",
    step: "07",
    badge: "Masking",
    title: "Apply Padding And Causal Masks",
    text: "Two masking strategies control correctness: ignore padded positions and stop the decoder from peeking into future tokens.",
    detail:
      "Without these masks, attention would leak information and training quality would collapse.",
    chips: ["padding mask", "causal mask", "decoder safety"],
    theme: "model",
  },
  {
    id: "stage-training",
    step: "08",
    badge: "Training loop",
    title: "Train With Shifted Targets",
    text: "Each batch runs through encoder and decoder, produces logits, computes cross-entropy loss, and updates parameters with backpropagation.",
    detail:
      "This stage learns embeddings, attention weights, and the rest of the transformer through repeated optimization steps.",
    chips: ["loss.backward()", "optimizer.step()", "CrossEntropyLoss"],
    theme: "train",
  },
  {
    id: "stage-multitask",
    step: "09",
    badge: "Multi-task learning",
    title: "Learn Task Switching Through Prefixes",
    text: "The same network learns how to respond differently based on task prefixes instead of relying on separate models.",
    detail:
      "That unified behavior is what makes this project feel like a true text-to-text transformer system.",
    chips: ["one model", "task routing", "shared weights"],
    theme: "train",
  },
  {
    id: "stage-inference",
    step: "10",
    badge: "Generation",
    title: "Decode Step By Step At Inference Time",
    text: "At inference, the input is encoded once and the decoder generates tokens autoregressively until a response is formed.",
    detail:
      "You experimented with greedy decoding and then upgraded to top-p sampling for more flexible generation.",
    chips: ["encode input", "decoder loop", "top-p sampling"],
    theme: "model",
  },
  {
    id: "stage-eval",
    step: "11",
    badge: "Evaluation",
    title: "Measure Task-Specific Performance",
    text: "Performance is checked with BLEU for translation, ROUGE for summarization, and exact-match style QA evaluation.",
    detail:
      "These metrics let you show that the system is not just architecturally interesting but also produces measurable task outputs.",
    chips: ["BLEU", "ROUGE", "QA metrics"],
    theme: "eval",
  },
  {
    id: "stage-persistence",
    step: "12",
    badge: "Persistence",
    title: "Save And Reload The Checkpoint",
    text: "The trained model is saved as a .pth checkpoint so it can be reused later without retraining from scratch.",
    detail:
      "That persistence step is what makes your notebook model portable enough to power a deployable frontend and backend.",
    chips: [".pth weights", "reload later", "reusable model"],
    theme: "serve",
  },
  {
    id: "stage-deploy",
    step: "13",
    badge: "Deployment",
    title: "Serve Through FastAPI",
    text: "The optional final step exposes inference through a Python API so the model can be connected to a real product UI.",
    detail:
      "This is the bridge from research notebook to application experience through an inference endpoint.",
    chips: ["FastAPI", "inference endpoint", "frontend integration"],
    theme: "serve",
  },
];

const showcasePoints = [
  "Single custom text-to-text model for multiple NLP workflows",
  "Checkpoint-backed Python backend built from the notebook architecture",
  "Frontend ready for Vercel and backend ready for Render",
  "Interactive controls for temperature, top-p, and output length",
];

/* ── Animated SVG Icons per theme ─────────────────────────────────────── */
const themeIcons: Record<StageTheme, React.ReactNode> = {
  data: (
    <svg viewBox="0 0 40 40" fill="none" className="stage-icon">
      <ellipse cx="20" cy="10" rx="14" ry="5" stroke="currentColor" strokeWidth="1.5">
        <animate attributeName="ry" values="5;6;5" dur="3s" repeatCount="indefinite" />
      </ellipse>
      <path d="M6 10v8c0 2.76 6.27 5 14 5s14-2.24 14-5v-8" stroke="currentColor" strokeWidth="1.5">
        <animate attributeName="opacity" values="0.6;1;0.6" dur="2s" repeatCount="indefinite" />
      </path>
      <path d="M6 18v8c0 2.76 6.27 5 14 5s14-2.24 14-5v-8" stroke="currentColor" strokeWidth="1.5">
        <animate attributeName="opacity" values="0.4;0.9;0.4" dur="2.5s" repeatCount="indefinite" />
      </path>
      <circle cx="20" cy="20" r="2" fill="currentColor">
        <animate attributeName="r" values="1.5;2.5;1.5" dur="2s" repeatCount="indefinite" />
        <animate attributeName="opacity" values="0.5;1;0.5" dur="2s" repeatCount="indefinite" />
      </circle>
    </svg>
  ),
  prep: (
    <svg viewBox="0 0 40 40" fill="none" className="stage-icon">
      <circle cx="20" cy="20" r="12" stroke="currentColor" strokeWidth="1.5" strokeDasharray="6 3">
        <animateTransform attributeName="transform" type="rotate" from="0 20 20" to="360 20 20" dur="8s" repeatCount="indefinite" />
      </circle>
      <circle cx="20" cy="20" r="7" stroke="currentColor" strokeWidth="1.5" strokeDasharray="4 4">
        <animateTransform attributeName="transform" type="rotate" from="360 20 20" to="0 20 20" dur="6s" repeatCount="indefinite" />
      </circle>
      <rect x="17" y="17" width="6" height="6" rx="1" stroke="currentColor" strokeWidth="1.5">
        <animateTransform attributeName="transform" type="rotate" from="0 20 20" to="90 20 20" dur="4s" repeatCount="indefinite" />
      </rect>
    </svg>
  ),
  model: (
    <svg viewBox="0 0 40 40" fill="none" className="stage-icon">
      <circle cx="20" cy="10" r="3" stroke="currentColor" strokeWidth="1.5">
        <animate attributeName="r" values="3;3.5;3" dur="2s" repeatCount="indefinite" />
      </circle>
      <circle cx="10" cy="25" r="3" stroke="currentColor" strokeWidth="1.5">
        <animate attributeName="r" values="3;3.5;3" dur="2.3s" repeatCount="indefinite" />
      </circle>
      <circle cx="30" cy="25" r="3" stroke="currentColor" strokeWidth="1.5">
        <animate attributeName="r" values="3;3.5;3" dur="2.6s" repeatCount="indefinite" />
      </circle>
      <circle cx="15" cy="35" r="2.5" stroke="currentColor" strokeWidth="1.5" />
      <circle cx="25" cy="35" r="2.5" stroke="currentColor" strokeWidth="1.5" />
      <line x1="20" y1="13" x2="10" y2="22" stroke="currentColor" strokeWidth="1" opacity="0.7">
        <animate attributeName="opacity" values="0.3;1;0.3" dur="1.8s" repeatCount="indefinite" />
      </line>
      <line x1="20" y1="13" x2="30" y2="22" stroke="currentColor" strokeWidth="1" opacity="0.7">
        <animate attributeName="opacity" values="0.3;1;0.3" dur="2.1s" repeatCount="indefinite" />
      </line>
      <line x1="10" y1="28" x2="15" y2="32.5" stroke="currentColor" strokeWidth="1" opacity="0.6" />
      <line x1="30" y1="28" x2="25" y2="32.5" stroke="currentColor" strokeWidth="1" opacity="0.6" />
      <line x1="10" y1="28" x2="25" y2="32.5" stroke="currentColor" strokeWidth="1" opacity="0.3" />
      <line x1="30" y1="28" x2="15" y2="32.5" stroke="currentColor" strokeWidth="1" opacity="0.3" />
    </svg>
  ),
  train: (
    <svg viewBox="0 0 40 40" fill="none" className="stage-icon">
      <path d="M20 6 L24 16 L20 14 L16 16 Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round">
        <animate attributeName="opacity" values="0.7;1;0.7" dur="1.5s" repeatCount="indefinite" />
      </path>
      <path d="M20 14 L26 22 L20 19 L14 22 Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round">
        <animate attributeName="opacity" values="0.5;1;0.5" dur="1.8s" repeatCount="indefinite" />
      </path>
      <path d="M20 19 L29 30 L20 26 L11 30 Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round">
        <animate attributeName="opacity" values="0.3;0.9;0.3" dur="2.1s" repeatCount="indefinite" />
      </path>
      <line x1="20" y1="30" x2="20" y2="36" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <animate attributeName="opacity" values="0.4;1;0.4" dur="1s" repeatCount="indefinite" />
      </line>
      <circle cx="15" cy="8" r="1" fill="currentColor" opacity="0.6">
        <animate attributeName="cy" values="8;4;8" dur="2s" repeatCount="indefinite" />
        <animate attributeName="opacity" values="0;0.8;0" dur="2s" repeatCount="indefinite" />
      </circle>
      <circle cx="26" cy="10" r="0.8" fill="currentColor" opacity="0.4">
        <animate attributeName="cy" values="10;5;10" dur="2.5s" repeatCount="indefinite" />
        <animate attributeName="opacity" values="0;0.6;0" dur="2.5s" repeatCount="indefinite" />
      </circle>
    </svg>
  ),
  eval: (
    <svg viewBox="0 0 40 40" fill="none" className="stage-icon">
      <line x1="8" y1="34" x2="8" y2="34" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
        <animate attributeName="y2" values="34;22;34" dur="3s" repeatCount="indefinite" />
      </line>
      <line x1="16" y1="34" x2="16" y2="34" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
        <animate attributeName="y2" values="34;14;34" dur="3s" begin="0.3s" repeatCount="indefinite" />
      </line>
      <line x1="24" y1="34" x2="24" y2="34" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
        <animate attributeName="y2" values="34;18;34" dur="3s" begin="0.6s" repeatCount="indefinite" />
      </line>
      <line x1="32" y1="34" x2="32" y2="34" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
        <animate attributeName="y2" values="34;10;34" dur="3s" begin="0.9s" repeatCount="indefinite" />
      </line>
      <polyline points="6,22 14,16 22,20 34,8" stroke="currentColor" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeLinejoin="round" strokeDasharray="60" strokeDashoffset="60">
        <animate attributeName="stroke-dashoffset" values="60;0;60" dur="4s" repeatCount="indefinite" />
      </polyline>
      <circle cx="34" cy="8" r="2" fill="currentColor">
        <animate attributeName="opacity" values="0;1;0" dur="4s" repeatCount="indefinite" />
      </circle>
    </svg>
  ),
  serve: (
    <svg viewBox="0 0 40 40" fill="none" className="stage-icon">
      <path d="M20 34 L12 26 L16 26 L16 16 L24 16 L24 26 L28 26 Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round">
        <animateTransform attributeName="transform" type="translate" values="0,0;0,-3;0,0" dur="2s" repeatCount="indefinite" />
      </path>
      <circle cx="20" cy="10" r="4" stroke="currentColor" strokeWidth="1.5">
        <animate attributeName="r" values="4;5;4" dur="2s" repeatCount="indefinite" />
        <animate attributeName="opacity" values="0.7;1;0.7" dur="2s" repeatCount="indefinite" />
      </circle>
      <circle cx="20" cy="10" r="7" stroke="currentColor" strokeWidth="0.5" opacity="0.4">
        <animate attributeName="r" values="7;9;7" dur="3s" repeatCount="indefinite" />
        <animate attributeName="opacity" values="0.2;0.5;0.2" dur="3s" repeatCount="indefinite" />
      </circle>
      <line x1="10" y1="38" x2="30" y2="38" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  ),
};

const themeColor: Record<StageTheme, string> = {
  data: "#7d78ff",
  prep: "#46c2ff",
  model: "#7af0c7",
  train: "#ffb060",
  eval: "#ff7bb1",
  serve: "#ff8a66",
};

/* ── 3D tilt card component ───────────────────────────────────────────── */
function TiltCard({
  children,
  className,
  theme,
}: {
  children: React.ReactNode;
  className?: string;
  theme: StageTheme;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const x = useMotionValue(0);
  const y = useMotionValue(0);
  const rotateX = useSpring(useTransform(y, [-0.5, 0.5], [8, -8]), { stiffness: 200, damping: 20 });
  const rotateY = useSpring(useTransform(x, [-0.5, 0.5], [-8, 8]), { stiffness: 200, damping: 20 });

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    x.set((e.clientX - rect.left) / rect.width - 0.5);
    y.set((e.clientY - rect.top) / rect.height - 0.5);
  };

  const handleMouseLeave = () => {
    x.set(0);
    y.set(0);
  };

  return (
    <motion.div
      ref={ref}
      className={className}
      style={{
        rotateX,
        rotateY,
        transformStyle: "preserve-3d",
        borderColor: `${themeColor[theme]}33`,
      }}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
    >
      {children}
    </motion.div>
  );
}

/* ── Animated step number ─────────────────────────────────────────────── */
function AnimatedStep({ step, theme }: { step: string; theme: StageTheme }) {
  const ref = useRef<HTMLSpanElement>(null);
  const isInView = useInView(ref, { once: true, margin: "-40px" });

  return (
    <motion.span
      ref={ref}
      className="pipeline-stage-step"
      style={{
        borderColor: `${themeColor[theme]}44`,
        background: `linear-gradient(135deg, ${themeColor[theme]}40, ${themeColor[theme]}18)`,
      }}
      initial={{ scale: 0, rotate: -180 }}
      animate={isInView ? { scale: 1, rotate: 0 } : {}}
      transition={{ type: "spring", stiffness: 260, damping: 20, delay: 0.2 }}
    >
      {step}
    </motion.span>
  );
}

/* ── Connector particles component (CSS-driven) ──────────────────────── */
function ConnectorParticles() {
  return (
    <div className="connector-particles-wrap">
      <div className="connector-particle p1" />
      <div className="connector-particle p2" />
      <div className="connector-particle p3" />
      <div className="connector-particle p4" />
      <div className="connector-particle p5" />
      <div className="connector-particle p6" />
    </div>
  );
}

/* ── Stage card animation variants ────────────────────────────────────── */
const cardVariants = {
  hidden: (isUp: boolean) => ({
    opacity: 0,
    y: isUp ? -80 : 80,
    scale: 0.85,
    rotateX: isUp ? 15 : -15,
  }),
  visible: {
    opacity: 1,
    y: 0,
    scale: 1,
    rotateX: 0,
    transition: {
      type: "spring" as const,
      stiffness: 100,
      damping: 18,
      mass: 1,
      staggerChildren: 0.08,
    },
  },
};

const childFade = {
  hidden: { opacity: 0, y: 12 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.5, ease: "easeOut" as const } },
};

const chipVariants = {
  hidden: { opacity: 0, scale: 0.6, y: 8 },
  visible: {
    opacity: 1,
    scale: 1,
    y: 0,
    transition: { type: "spring" as const, stiffness: 300, damping: 20 },
  },
};

const apiBaseUrl =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ?? "http://localhost:8000";

export default function HomePage() {
  const [task, setTask] = useState<Task>("translation");
  const [text, setText] = useState(examples.translation);
  const [context, setContext] = useState(defaultContext);
  const [temperature, setTemperature] = useState("0.9");
  const [topP, setTopP] = useState("0.9");
  const [maxNewTokens, setMaxNewTokens] = useState("50");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ApiResponse | null>(null);

  const activeMeta = useMemo(() => taskMeta[task], [task]);

  const switchTask = (nextTask: Task) => {
    setTask(nextTask);
    setText(examples[nextTask]);
    setError("");
    setResult(null);
    if (nextTask === "question_answering") {
      setContext(defaultContext);
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${apiBaseUrl}/api/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          task,
          text,
          context: task === "question_answering" ? context : undefined,
          temperature: Number(temperature),
          top_p: Number(topP),
          max_new_tokens: Number(maxNewTokens),
        }),
      });

      if (!response.ok) {
        const payload = (await response.json()) as { detail?: string };
        throw new Error(payload.detail || "Request failed");
      }

      const data = (await response.json()) as ApiResponse;
      setResult(data);
    } catch (submissionError) {
      const message =
        submissionError instanceof Error ? submissionError.message : "Something went wrong.";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="page-shell">
      {/* ── Hero Section ─────────────────────────────────────────────── */}
      <section className="hero-grid">
        <motion.div
          className="hero-copy glass reveal-up"
          initial={{ opacity: 0, y: 40 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, ease: "easeOut" }}
        >
          <p className="eyebrow">Unified Text-to-Text Transformer</p>
          <h1>From notebook experiment to deployable multi-task AI system.</h1>
          <p className="lede">
            This showcase wraps your custom transformer in a production-style web stack with a
            Python inference API, a Vercel-ready frontend, and a visual model architecture story.
          </p>

          <div className="hero-actions">
            <motion.a
              href="#workspace"
              className="primary-link"
              whileHover={{ scale: 1.05, boxShadow: "0 24px 50px rgba(30,139,255,0.4)" }}
              whileTap={{ scale: 0.97 }}
            >
              Try the model
            </motion.a>
            <motion.a
              href="#architecture"
              className="secondary-link"
              whileHover={{ scale: 1.05, borderColor: "rgba(122,240,199,0.5)" }}
              whileTap={{ scale: 0.97 }}
            >
              View animated pipeline
            </motion.a>
          </div>
        </motion.div>

        <motion.div
          className="hero-rail"
          initial={{ opacity: 0, x: 60 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.9, delay: 0.15, ease: "easeOut" }}
        >
          <motion.div
            className="hero-card glass floating-card"
            whileHover={{ y: -6, boxShadow: "0 32px 80px rgba(70,194,255,0.2)" }}
          >
            <p className="card-label">Project showcase</p>
            <strong>Multi-task inference</strong>
            <span>Translation, summarization, and context-based QA from one checkpoint.</span>
          </motion.div>

          <motion.div
            className="hero-card glass floating-card delay-float"
            whileHover={{ y: -6, boxShadow: "0 32px 80px rgba(122,240,199,0.2)" }}
          >
            <p className="card-label">Architecture</p>
            <strong>13-stage end-to-end ML pipeline</strong>
            <span>Data ingestion, modeling, training, evaluation, persistence, and deployment.</span>
          </motion.div>

          <motion.div
            className="hero-card warning-card"
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.4, duration: 0.7 }}
            whileHover={{ scale: 1.02 }}
          >
            <p className="card-label">Important note</p>
            <strong>Research demo, not a production-accurate model</strong>
            <span>
              This model was trained on only a few datasets, so outputs can be unstable,
              incomplete, or incorrect.
            </span>
          </motion.div>
        </motion.div>
      </section>

      {/* ── Showcase Section ─────────────────────────────────────────── */}
      <section className="showcase-grid">
        <motion.div
          className="glass section-card"
          initial={{ opacity: 0, y: 40 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: "-60px" }}
          transition={{ duration: 0.7 }}
        >
          <p className="section-kicker">What this project includes</p>
          <h2>Built as a full-stack NLP showcase.</h2>
          <div className="showcase-list">
            {showcasePoints.map((point, i) => (
              <motion.div
                key={point}
                className="showcase-item"
                initial={{ opacity: 0, x: -30 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1, duration: 0.5 }}
              >
                <span className="dot" />
                <p>{point}</p>
              </motion.div>
            ))}
          </div>
        </motion.div>

        <motion.div
          className="glass section-card"
          initial={{ opacity: 0, y: 40 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, margin: "-60px" }}
          transition={{ duration: 0.7, delay: 0.15 }}
        >
          <p className="section-kicker">Model note</p>
          <h2>What to say when presenting it.</h2>
          <div className="narrative-box">
            <p>
              This project demonstrates a custom transformer trained on a limited set of NLP
              datasets. It shows the full workflow clearly, but the generated output should be
              treated as experimental and not always correct.
            </p>
          </div>
        </motion.div>
      </section>

      {/* ── Architecture / Pipeline Section ───────────────────────────── */}
      <section id="architecture" className="architecture-shell">
        <div className="aurora-bg" aria-hidden="true" />
        <motion.div
          className="architecture-header"
          initial={{ opacity: 0, y: 30 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.8 }}
        >
          <p className="section-kicker">Full project pipeline</p>
          <h2>Thirteen stages flowing through one animated system.</h2>
          <p>
            This diagram maps the actual notebook pipeline from dataset ingestion all the way to
            checkpoint reuse and FastAPI serving. Scroll sideways on smaller screens to follow the
            full transformer journey.
          </p>
        </motion.div>

        <div className="pipeline-viewport">
          <div className="pipeline-track">
            <div className="pipeline-backbeam" aria-hidden="true" />
            {architectureStages.map((stage, index) => {
              const isUp = index % 2 === 0;
              return (
                <div
                  key={stage.id}
                  className={`pipeline-segment ${isUp ? "up" : "down"} theme-${stage.theme} ${stage.featured ? "focus-stage" : ""}`}
                >
                  <motion.div
                    custom={isUp}
                    variants={cardVariants}
                    initial="hidden"
                    whileInView="visible"
                    viewport={{ once: true, margin: "-30px" }}
                  >
                    <TiltCard
                      className="pipeline-stage-card glass"
                      theme={stage.theme}
                    >
                      <div className="pipeline-stage-shell">
                        {/* Animated orb unique to theme */}
                        <div
                          className="pipeline-theme-orb"
                          style={{ background: `radial-gradient(circle, ${themeColor[stage.theme]}30, transparent 70%)` }}
                        />

                        <motion.div className="pipeline-stage-cap" variants={childFade}>
                          <AnimatedStep step={stage.step} theme={stage.theme} />
                          <motion.span
                            className="pipeline-stage-badge"
                            style={{ borderColor: `${themeColor[stage.theme]}30` }}
                            whileHover={{ scale: 1.1, borderColor: `${themeColor[stage.theme]}88` }}
                          >
                            {stage.badge}
                          </motion.span>
                        </motion.div>

                        {/* SVG icon for this theme */}
                        <motion.div
                          className="stage-icon-wrap"
                          style={{ color: themeColor[stage.theme] }}
                          variants={childFade}
                        >
                          {themeIcons[stage.theme]}
                        </motion.div>

                        <motion.h3 variants={childFade}>{stage.title}</motion.h3>
                        <motion.p variants={childFade}>{stage.text}</motion.p>
                        <motion.div className="pipeline-chip-row" variants={childFade}>
                          {stage.chips.map((chip, ci) => (
                            <motion.span
                              key={chip}
                              className="pipeline-chip"
                              style={{ borderColor: `${themeColor[stage.theme]}22` }}
                              variants={chipVariants}
                              whileHover={{
                                scale: 1.15,
                                boxShadow: `0 0 16px ${themeColor[stage.theme]}60`,
                                borderColor: `${themeColor[stage.theme]}88`,
                              }}
                              transition={{ delay: ci * 0.06 }}
                            >
                              {chip}
                            </motion.span>
                          ))}
                        </motion.div>
                        <motion.div className="pipeline-stage-detail" variants={childFade}>
                          {stage.detail}
                        </motion.div>
                      </div>
                    </TiltCard>
                  </motion.div>

                  <div className="pipeline-bridge" aria-hidden="true" />
                  <div className="pipeline-node-wrap" aria-hidden="true">
                    <span className="pipeline-node-ring ring-one" style={{ borderColor: `${themeColor[stage.theme]}70` }} />
                    <span className="pipeline-node-ring ring-two" style={{ borderColor: `${themeColor[stage.theme]}50` }} />
                    <span
                      className="pipeline-node-core"
                      style={{
                        background: `linear-gradient(135deg, ${themeColor[stage.theme]}, ${themeColor[stage.theme]}cc)`,
                        boxShadow: `0 0 20px ${themeColor[stage.theme]}aa`,
                      }}
                    />
                  </div>

                  {index < architectureStages.length - 1 ? (
                    <div className={`pipeline-connector connector-${index + 1}`} aria-hidden="true">
                      <span className="pipeline-connector-track" />
                      <ConnectorParticles />
                      <span className="pipeline-signal signal-a" />
                      <span className="pipeline-signal signal-b" />
                      <span className="pipeline-signal signal-c" />
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* ── Disclaimer ───────────────────────────────────────────────── */}
      <motion.section
        className="disclaimer-banner"
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true }}
        transition={{ duration: 0.6 }}
      >
        <p>
          This project is best presented as a custom NLP demo. Since the model was trained on a
          small set of datasets, some responses may be inaccurate or low quality.
        </p>
      </motion.section>

      {/* ── Workspace ────────────────────────────────────────────────── */}
      <section id="workspace" className="workspace">
        <div className="task-switcher">
          {Object.entries(taskMeta).map(([key, meta]) => (
            <motion.button
              key={key}
              type="button"
              className={task === key ? "task-button active" : "task-button"}
              onClick={() => switchTask(key as Task)}
              whileHover={{ scale: 1.06 }}
              whileTap={{ scale: 0.95 }}
            >
              {meta.label}
            </motion.button>
          ))}
        </div>

        <div className="panel-grid">
          <form className="panel glass input-panel" onSubmit={handleSubmit}>
            <div className="panel-header">
              <p className="section-kicker">Interactive workspace</p>
              <h2>{activeMeta.label}</h2>
              <p>{activeMeta.description}</p>
            </div>

            <label className="field">
              <span>{activeMeta.inputLabel}</span>
              <textarea
                value={text}
                onChange={(event) => setText(event.target.value)}
                placeholder={activeMeta.placeholder}
                rows={8}
                required
              />
            </label>

            {task === "question_answering" && (
              <label className="field">
                <span>{activeMeta.contextLabel}</span>
                <textarea
                  value={context}
                  onChange={(event) => setContext(event.target.value)}
                  placeholder={activeMeta.contextPlaceholder}
                  rows={8}
                  required
                />
              </label>
            )}

            <div className="controls">
              <label className="field compact">
                <span>Temperature</span>
                <input
                  type="number"
                  min="0.1"
                  max="2"
                  step="0.1"
                  value={temperature}
                  onChange={(event) => setTemperature(event.target.value)}
                />
              </label>

              <label className="field compact">
                <span>Top-p</span>
                <input
                  type="number"
                  min="0.1"
                  max="1"
                  step="0.05"
                  value={topP}
                  onChange={(event) => setTopP(event.target.value)}
                />
              </label>

              <label className="field compact">
                <span>Max new tokens</span>
                <input
                  type="number"
                  min="8"
                  max="128"
                  step="1"
                  value={maxNewTokens}
                  onChange={(event) => setMaxNewTokens(event.target.value)}
                />
              </label>
            </div>

            <motion.button
              className="submit-button"
              type="submit"
              disabled={loading}
              whileHover={{ scale: 1.03, boxShadow: "0 20px 50px rgba(30,139,255,0.35)" }}
              whileTap={{ scale: 0.98 }}
            >
              {loading ? "Generating response..." : "Run model"}
            </motion.button>
          </form>

          <div className="panel glass output-panel">
            <div className="panel-header">
              <p className="section-kicker">Response preview</p>
              <h2>Model Output</h2>
              <p>
                Output quality may vary because this checkpoint was trained on a limited subset of
                tasks and examples.
              </p>
            </div>

            {error ? <div className="error-box">{error}</div> : null}

            {result ? (
              <motion.div
                className="result-block"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5 }}
              >
                <div className="result-meta">
                  <span>{result.model_name}</span>
                  <span>{result.task.replace("_", " ")}</span>
                </div>
                <p className="result-text">{result.output || "No text returned."}</p>
                <div className="prompt-box">
                  <strong>Prompt sent to backend</strong>
                  <p>{result.prompt}</p>
                </div>
              </motion.div>
            ) : (
              <div className="empty-state">
                <p>
                  Select a task, enter some text, and test the model. Treat the results as an
                  experimental demo rather than guaranteed-correct output.
                </p>
              </div>
            )}
          </div>
        </div>
      </section>
    </main>
  );
}
