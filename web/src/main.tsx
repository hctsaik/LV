import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { UiLanguageProvider } from "./UiLanguage";
import "./styles.css";
import "./workspaceShell.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <UiLanguageProvider><App /></UiLanguageProvider>
  </React.StrictMode>,
);
