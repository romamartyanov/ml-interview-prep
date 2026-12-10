// Progress persistence in IndexedDB (falls back to memory if IndexedDB is unavailable).
import type { CardRec } from "./srs";

const DB = "ml-interview-prep", STORE = "cards";
let mem: Record<string, CardRec> | null = null;
/** False once IndexedDB failed or hung: progress then lives in memory only and the UI warns. */
export let persistent = true;

function open(): Promise<IDBDatabase> {
  return new Promise((res, rej) => {
    setTimeout(() => rej(new Error("IndexedDB did not respond")), 2000);
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE, { keyPath: "id" });
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}

export async function loadAll(): Promise<Record<string, CardRec>> {
  try {
    const db = await open();
    return await new Promise((res, rej) => {
      const q = db.transaction(STORE).objectStore(STORE).getAll();
      q.onsuccess = () => res(Object.fromEntries((q.result as CardRec[]).map((c) => [c.id, c])));
      q.onerror = () => rej(q.error);
    });
  } catch {
    persistent = false;
    return (mem ??= {});
  }
}

export async function save(recs: CardRec[]): Promise<void> {
  try {
    const db = await open();
    await new Promise<void>((res, rej) => {
      const tx = db.transaction(STORE, "readwrite");
      recs.forEach((r) => tx.objectStore(STORE).put(r));
      tx.oncomplete = () => res();
      tx.onerror = () => rej(tx.error);
    });
  } catch {
    persistent = false;
    mem ??= {};
    recs.forEach((r) => (mem![r.id] = r));
  }
}

export async function exportJSON(): Promise<string> {
  return JSON.stringify({ version: 1, exported: new Date().toISOString(), cards: Object.values(await loadAll()) }, null, 1);
}

export async function importJSON(text: string): Promise<number> {
  const data = JSON.parse(text);
  if (data?.version !== 1 || !Array.isArray(data.cards)) throw new Error("Not a progress export (version 1)");
  await save(data.cards as CardRec[]);
  return data.cards.length;
}
