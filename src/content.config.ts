// Content collections hold STRUCTURE only (ids, levels, order, layout).
// Every human-readable string lives in the localization tables under src/i18n/.
import { defineCollection, z } from "astro:content";
import { glob } from "astro/loaders";

const level = z.enum(["mid", "senior", "lead"]);

// Visualisation components that a concept page can place with {viz: Name}. Register new ones here
// and in src/components/ConceptBody.astro (VIZ REGISTRY).
export const VIZ = [
  "AttentionStepper",
  "ScalingViz",
  "AttentionCostCalc",
  "KVCacheStepper",
  "KVMemoryCalc",
  "BackpropGraph",
  "GradientFlow",
  "IouPlayground",
  "NmsStepper",
  "LoraMatrices",
  "LowRankSvd",
  "NormAxes",
  "BnTrainEval",
  "PatchifyExplorer",
  "PosEmbedSimilarity",
  "ConvStepper",
  "ReceptiveFieldExplorer",
  "SamplingPlayground",
  "SpeculativeStepper",
  "BitLayoutExplorer",
  "QuantizeRow",
  "BlockExplorer",
  "TransformerCostCalc",
  "DecodeRoofline",
  "KvAllocSim",
  "TrainMemoryCalc",
  "DpoPlayground",
  "ToyDiffusion",
  "NoiseSchedule",
  "FlowPaths",
  "TokenCalc",
  "WhatGetsTrained",
  "LoraMix",
  "OptimizerRace",
  "LrSchedule",
  "MuonOrthogonalize",
  "Fp8ScalingLab",
  "ThresholdLab",
  "CalibrationLab",
  "RankingMetrics",
  "BpeMerges",
  "LossCurves",
  "ClipSimilarity",
  "AnchorMatching",
  "DetrMatching",
  "BiasVariance",
  "DecisionBoundary",
  "TreeExplorer",
  "BoostingStepper",
  "JudgeArena",
  "EvalNoise",
  "TrainingSignals",
  "EarlySignal",
  "LossDoctor",
  "HealthMonitor",
  "ParallelismPlanner",
  "PipelineSchedule",
  "AgentTrace",
  "AgentReliability",
  "RouterPlayground",
  "MoeCalculator",
  "SegTasks",
  "HiResDetail",
  "AnnExplorer",
  "AnnRecallLab",
  "VectorMemoryCalc",
  "OverfitLab",
  "DoubleDescent",
  "CnnBlockLab",
  "ResidualFlow",
  "TestTimeScaling",
  "RlvrSignal",
  "LeakageLab",
  "SplitSchemes",
  "RagPipelineLab",
  "RagCostCalc",
  "ServingLab",
  "RolloutSim",
  "SoftTargetLab",
  "KlFit",
  "ImageTokenExplorer",
  "VlmPrefillCalc",
  "TemporalLab",
  "LongVideoPlanner",
  "FlashTiles",
  "ArchPlanner",
  "CollapseLab",
  "DinoHeadLab",
  "DriftMonitorLab",
  "AbTestLab",
] as const;

export type Block =
  | { h2: string }
  | { md: string; class?: string }
  | { viz: (typeof VIZ)[number] }
  | { level: "senior" | "lead"; teaser: string; body: Block[] };

const block: z.ZodType<Block> = z.lazy(() =>
  z.union([
    z.object({ h2: z.string() }).strict(),
    z.object({ md: z.string(), class: z.string().optional() }).strict(),
    z.object({ viz: z.enum(VIZ) }).strict(),
    z.object({ level: z.enum(["senior", "lead"]), teaser: z.string(), body: z.array(block) }).strict(),
  ]),
);

const concepts = defineCollection({
  loader: glob({ pattern: "**/*.yaml", base: "./src/content/concepts" }),
  schema: z.object({
    track: z.enum(["core", "llm", "cv", "gen"]),
    order: z.number().default(100),
    level: level.default("mid"), // the lowest level the page is written for; non-mid pages get a badge
    status: z.enum(["draft", "ready"]).default("draft"),
    prereqs: z.array(z.string()).default([]),
    related: z.array(z.string()).default([]),
    drill: z.string().optional(),
    vault: z.object({
      picks: z.array(z.string()).min(1), // exact vault note titles, "go deeper"
      trendTags: z.array(z.string()).default([]), // tags for the recent-trends feed
    }),
    body: z.array(block).min(1),
  }),
});

const questions = defineCollection({
  loader: glob({ pattern: "*.yaml", base: "./src/content/questions" }),
  schema: z.object({
    concept: z.string(),
    questions: z.array(
      z.object({
        id: z.string(),
        level,
        type: z.enum(["definition", "tradeoff", "debugging", "design", "numbers"]),
      }),
    ),
  }),
});

const drills = defineCollection({
  loader: glob({ pattern: "*/drill.yaml", base: "./src/content/drills" }),
  schema: z.object({ concept: z.string(), level, minutes: z.number() }),
});

const cases = defineCollection({
  loader: glob({ pattern: "*.yaml", base: "./src/content/cases" }),
  schema: z.object({
    order: z.number().default(100),
    vaultPicks: z.array(z.string()).default([]),
    diagram: z.object({
      lanes: z.array(z.object({ id: z.string(), y: z.number(), h: z.number() })),
      nodes: z.array(z.object({ id: z.string(), x: z.number(), y: z.number(), w: z.number() })),
      edges: z.array(z.tuple([z.string(), z.string()])),
    }),
    stages: z.array(z.object({ id: z.string(), min: z.number(), nodes: z.array(z.string()) })).min(1),
  }),
});

export const collections = { concepts, questions, drills, cases };
