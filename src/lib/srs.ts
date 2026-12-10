// Spaced repetition on top of ts-fsrs. Pure functions: (record, rating, now) -> record.
import { createEmptyCard, fsrs, generatorParameters, Rating, State, type Card, type Grade } from "ts-fsrs";

export interface StoredCard extends Omit<Card, "due" | "last_review"> { due: string; last_review?: string }
export interface CardRec { id: string; card: StoredCard; history: { at: string; rating: Grade }[] }

const f = fsrs(generatorParameters({ enable_fuzz: true, request_retention: 0.9 }));
/** Grade labels are localized (ui.yaml review.grade.<grade>); key = keyboard shortcut. */
export const GRADES: { grade: Grade; key: string }[] = [
  { grade: Rating.Again, key: "1" },
  { grade: Rating.Hard, key: "2" },
  { grade: Rating.Good, key: "3" },
  { grade: Rating.Easy, key: "4" },
];

const toCard = (s: StoredCard): Card => ({ ...s, due: new Date(s.due), last_review: s.last_review ? new Date(s.last_review) : undefined });
const fromCard = (c: Card): StoredCard => ({ ...c, due: c.due.toISOString(), last_review: c.last_review?.toISOString() });

export function review(rec: CardRec | undefined, id: string, grade: Grade, now = new Date()): CardRec {
  const card = rec ? toCard(rec.card) : createEmptyCard(now);
  const next = f.next(card, now, grade).card;
  return { id, card: fromCard(next), history: [...(rec?.history ?? []), { at: now.toISOString(), rating: grade }] };
}

/** Human-readable interval each grade would schedule, e.g. {1:"1m", 3:"10m", 4:"8d"}. */
export function preview(rec: CardRec | undefined, now = new Date()): Record<number, string> {
  const card = rec ? toCard(rec.card) : createEmptyCard(now);
  const out: Record<number, string> = {};
  const rep = f.repeat(card, now);
  for (const { grade } of GRADES) out[grade] = humanize(rep[grade].card.due.getTime() - now.getTime());
  return out;
}

export function humanize(ms: number): string {
  const m = Math.round(ms / 60000);
  if (m < 60) return `${Math.max(1, m)}m`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h}h`;
  const d = Math.round(h / 24);
  if (d < 60) return `${d}d`;
  return `${Math.round(d / 30)}mo`;
}

export const isDue = (rec: CardRec | undefined, now = new Date()) => !rec || new Date(rec.card.due) <= now;
export const isNew = (rec: CardRec | undefined) => !rec || rec.card.state === State.New;
/** "Known" = last grade Good/Easy and the card has graduated from learning. */
export const isKnown = (rec: CardRec | undefined) =>
  !!rec && rec.card.state === State.Review && (rec.history.at(-1)?.rating ?? 0) >= Rating.Good;
