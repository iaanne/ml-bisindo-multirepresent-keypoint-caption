import { useEffect, useState } from "react";

export type Route = "realtime" | "isyarat" | "model" | "metodologi";

function readRoute(): Route {
  const hash = window.location.hash.replace(/^#\/?/, "");
  if (hash.startsWith("model")) return "model";
  if (hash.startsWith("isyarat")) return "isyarat";
  if (hash.startsWith("metodologi")) return "metodologi";
  return "realtime";
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(readRoute);

  useEffect(() => {
    const onChange = () => setRoute(readRoute());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  return route;
}
