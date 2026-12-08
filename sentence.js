export function createSentenceComposer(threshold = 0.85) {
  let enabled = false;
  let committed = false;
  let nextId = 1;
  let words = [];

  return {
    get enabled() { return enabled; },
    get words() { return [...words]; },
    setEnabled(value) { enabled = Boolean(value); },
    nextGesture() { committed = false; },
    acceptPrediction({ label, confidence }) {
      if (!enabled || committed || typeof label !== "string" || !label.trim() ||
          !Number.isFinite(confidence) || confidence <= threshold) return false;
      words.push({ id: nextId++, label: label.trim() });
      committed = true;
      return true;
    },
    remove(id) { words = words.filter((word) => word.id !== id); },
    clear() {
      words = [];
      committed = true;
    },
  };
}
