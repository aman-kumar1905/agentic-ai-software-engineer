# Agentic AI Software Engineer — Control Plane Frontend

A React + TypeScript + Vite single-page application providing an interactive dashboard and human-in-the-loop (HITL) control plane for autonomous engineering workflows.

## Features

- **Overview & Analytics**: High-level system metrics, active runs, failure categorizations, and model usage statistics.
- **Run Configuration**: Create and dispatch autonomous engineering runs with repository validation and optional idempotency keys.
- **Interactive Stepper & Live Terminal**: Real-time visual progress through pipeline stages (`router` through `git_commit` and `publish-pr`).
- **HITL Approval Gate**: Unified diff viewer, policy compliance cards, risk scoring, and cryptographic patch-hash verification.
- **Pull Request Management**: Seamless promotion of approved, committed branches to GitHub Pull Requests.
- **Audit Log Explorer**: Tamper-evident, hash-chained log inspection for security and compliance.

## Getting Started

### Prerequisites

- Node.js 18+ (tested on Node.js v24.22.0)
- npm 9+ (tested on npm 11.19.1)
- Backend API Gateway running on `http://127.0.0.1:8000`

### Installation

```bash
cd frontend
npm install
```

### Development Server

```bash
npm run dev
```

The application starts by default at `http://localhost:5173`.

In development mode, Vite's dev server automatically proxies `/api` and `/health` to `http://127.0.0.1:8000` (configured in `vite.config.ts`), eliminating local cross-origin and loopback routing issues.

---

## Production Build & `VITE_API_BASE_URL` Configuration

```bash
npm run build
```

This compiles TypeScript (`tsc`) and bundles optimized production assets into `dist/`.

> [!IMPORTANT]
> **Configuring `VITE_API_BASE_URL` for Production:**
>
> Vite evaluates and bakes environment variables starting with `VITE_` into client-side JavaScript bundles **at compile time**.
>
> 1. **Separate Host / CDN Deployments (Required)**:
>    If the static frontend is hosted on a separate domain, CDN (e.g., S3/CloudFront, Cloudflare Pages, Vercel, Netlify), or different port without an API gateway reverse proxy, you **must set `VITE_API_BASE_URL` before building**:
>    ```bash
>    VITE_API_BASE_URL=https://api.yourdomain.com npm run build
>    ```
>    Alternatively, define `VITE_API_BASE_URL` in a `frontend/.env.production` file.
>
> 2. **Unified Reverse Proxy Deployments (Default / Omitted)**:
>    If your production infrastructure uses a reverse proxy (e.g., Nginx, Traefik, AWS ALB) that routes both the frontend bundle and `/api` requests under the same origin, you can omit `VITE_API_BASE_URL`. The client will use relative paths (`/api/...`) routed automatically by the reverse proxy.

### Previewing the Production Build

```bash
npm run preview
```

---

## Running Tests

Execute the frontend unit test suite:

```bash
npm test
```

This invokes Vitest in headless mode (`vitest run`), validating the API client, page components, and approval views.
