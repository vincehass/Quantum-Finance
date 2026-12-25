import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@fontsource/jetbrains-mono/700.css";
import "dockview-react/dist/styles/dockview.css";
import "./theme.css";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { start } from "./store";

start();
createRoot(document.getElementById("root")!).render(<App />);
