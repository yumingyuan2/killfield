// Enabled only by the local Infinity host. Never reload an arena, a ranked
// attempt, a human match or an export in the middle of a game.
export function watchBuild({state, refresh, notify}) {
  let current, timer, stopped=false, pending=false;
  async function check() {
    if(stopped||pending)return;
    pending=true;
    clearTimeout(timer);
    try {
      const response=await fetch("./infinity-live.json",{cache:"no-store",signal:AbortSignal.timeout(3000)});
      if(!response.ok)return;
      const {build}=await response.json();
      if(stopped||!/^[0-9a-f]{64}$/.test(build))return;
      if(!current)current=build;
      if(current===build)return;
      const mode=state();
      if(mode==="auto") {
        stop();
        refresh();
      } else if(mode==="manual") {
        notify(refresh);
      }
    } catch {
      // The launcher can briefly disappear while a new build is being published.
    } finally {
      pending=false;
      if(!stopped)timer=setTimeout(check,document.hidden?5000:1000);
    }
  }
  function stop() {
    stopped=true;
    clearTimeout(timer);
    document.removeEventListener("visibilitychange",check);
  }
  document.addEventListener("visibilitychange",check);
  check();
  return stop;
}
