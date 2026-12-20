import { Planner } from "./infinity.js";

let planner;
const now = () => performance.timeOrigin + performance.now();

self.onmessage = async ({data}) => {
  if (data.module) {
    const instance = await WebAssembly.instantiate(data.module, {});
    planner = new Planner(instance.exports);
    self.postMessage({ready:true});
    return;
  }
  const { id, board, params, warm, actions, width, stages, deadline, stop } = data;
  if (now() >= stop) return;
  planner.load(board, params, warm);
  for (const depth of stages) {
    const rows = [];
    for (const action of actions) {
      if (now() >= stop || (depth !== stages[0] && now() >= deadline)) break;
      const r = planner.search(action, depth, width);
      rows.push(r);
    }
    if (rows.length && now() < stop) {
      self.postMessage({ id, depth, rows }, rows.map((r) => r.buffer));
    }
    if (rows.length < actions.length || now() >= deadline) break;
  }
};
