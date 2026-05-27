// JDB AI Voice Assistant — Railway/Node server
// Serves the static demo + the /api/chat endpoint (reuses the Vercel handler logic).
import express from "express";
import { fileURLToPath } from "url";
import { dirname, join } from "path";
import chatHandler from "./api/chat.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const app = express();

// Trust Railway/proxy so req.headers['x-forwarded-for'] / host are correct
app.set("trust proxy", true);
app.use(express.json({ limit: "64kb" }));

// ---- API: reuse the exact same handler used on Vercel ----
// The Vercel handler signature (req, res) is compatible with Express:
//   req.headers, req.body, res.status().json() all line up.
app.post("/api/chat", (req, res) => chatHandler(req, res));

// ---- Static files ----
app.use(
  express.static(__dirname, {
    extensions: ["html"],
    setHeaders(res) {
      res.setHeader("Permissions-Policy", "microphone=(self)");
      res.setHeader("X-Content-Type-Options", "nosniff");
      res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
    },
  })
);

// Root → the demo
app.get("/", (_req, res) => res.sendFile(join(__dirname, "jdb_demo.html")));

// Health check (Railway likes this)
app.get("/healthz", (_req, res) => res.status(200).send("ok"));

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`JDB AI demo listening on :${PORT}`);
});
