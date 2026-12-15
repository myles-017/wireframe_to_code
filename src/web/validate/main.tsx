import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { CANDIDATE_VERSION } from "./candidateMeta";
import Candidate from "./Candidate";

document.documentElement.dataset.candidateVersion = CANDIDATE_VERSION;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Candidate />
  </StrictMode>
);
