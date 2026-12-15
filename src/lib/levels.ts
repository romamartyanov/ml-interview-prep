// Language-neutral ids only. Labels live in src/i18n/ui.yaml (level.*, track.*, qtype.*).
export const LEVELS = ["mid", "senior", "lead"] as const;
export type Level = (typeof LEVELS)[number];
export const levelRank = (l: Level) => LEVELS.indexOf(l);

export const TRACKS = ["core", "llm", "cv", "gen"] as const;
export type Track = (typeof TRACKS)[number];

export const QUESTION_TYPES = ["definition", "tradeoff", "debugging", "design", "numbers"] as const;
export type QuestionType = (typeof QUESTION_TYPES)[number];
