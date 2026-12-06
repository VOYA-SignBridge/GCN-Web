import { defineConfig } from "vite";

const [owner, repository] = (process.env.GITHUB_REPOSITORY || "").split("/");
const isUserSite = repository?.toLowerCase() === `${owner?.toLowerCase()}.github.io`;
const pagesBase = repository && !isUserSite ? `/${repository}/` : "/";

export default defineConfig({
  base: process.env.VOYA_WEB_BASE || (process.env.GITHUB_ACTIONS === "true" ? pagesBase : "/"),
});
