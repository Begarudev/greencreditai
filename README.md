# GreenCredit AI - Multi-Agent Sustainable Credit Scoring Platform

A hackathon project that uses multi-agent AI orchestration to provide sustainable credit scoring for green SMEs in emerging markets.

![GreenCredit AI](https://img.shields.io/badge/GreenCredit-AI-green) ![Convex](https://img.shields.io/badge/Backend-Convex-orange) ![Next.js](https://img.shields.io/badge/Frontend-Next.js-black) ![Gemini](https://img.shields.io/badge/LLM-Gemini%202.0-blue)

## 🌱 Overview

GreenCredit AI addresses the $5.2 trillion financing gap for green SMEs by providing:

- **Dual Credit Scoring**: Financial risk + Sustainability impact scores
- **Multi-Agent AI**: 4 specialized agents collaborating in real-time
- **Explainable AI**: SHAP-based explanations and actionable improvement suggestions
- **SDG Alignment**: Tracks contribution to UN Sustainable Development Goals
- **Bias-Free**: GDPR/ECOA compliant fairness checks

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (Next.js)                       │
│  Dashboard │ Agent Chat │ Score Viz │ SHAP Charts │ i18n   │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                    Convex Backend                            │
│  Real-time DB │ Agent Orchestration │ Session Management     │
└─────────────────────────┬───────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│ Data Agent    │ │ Risk Agent    │ │ Explain Agent │
│ Orchestrator  │ │ Assessment    │ │ SHAP/Bias     │
└───────────────┘ └───────────────┘ └───────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   Portfolio Agent     │
              │   Loan Optimization   │
              └───────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- [Bun](https://bun.sh/) (v1.0+)
- [Convex Account](https://convex.dev/)
- [OpenRouter API Key](https://openrouter.ai/)

### 1. Clone & Install

```bash
git clone <repo-url>
cd greencreditai/frontend
bun install
```

### 2. Configure Environment

```bash
cp .env.example .env.local
```

Edit `.env.local` with your credentials:

```env
CONVEX_DEPLOYMENT=your-deployment-name
NEXT_PUBLIC_CONVEX_URL=https://your-deployment.convex.cloud
OPENROUTER_API_KEY=sk-or-v1-your-key
```

### 3. Setup Convex

```bash
bunx convex dev
```

This will:
- Push your schema to Convex
- Generate TypeScript types
- Start the Convex dev server

### 4. Run Development Server

```bash
bun run dev
```

Open [http://localhost:3000](http://localhost:3000)

### 5. Seed Database

Click the refresh icon in the SME Directory panel to seed 100 synthetic SMEs.

## 🤖 Agent Pipeline

The system uses 4 specialized AI agents:

| Agent | Role | Output |
|-------|------|--------|
| **Data Orchestrator** | Collects & enriches SME data | Quality score, data completeness |
| **Risk Assessment** | Dual scoring (financial + ESG) | Financial & sustainability scores |
| **Explainability** | SHAP analysis, counterfactuals | Feature impacts, improvement roadmap |
| **Portfolio Optimizer** | Loan structuring | Amount, rate, green incentives |

## 📊 Features

### Dashboard
- SME directory with country/industry filters
- Real-time agent collaboration chat
- Dual score visualization (radial gauge)

### Credit Analysis
- SHAP waterfall charts for decision explanation
- Feature importance rankings
- Sustainability improvement roadmap
- Bias/fairness verification

### Loan Recommendation
- Risk-adjusted loan amounts
- Green incentive calculations
- Interest rate optimization

## 🌍 i18n Support

Currently supports:
- 🇬🇧 English
- 🇮🇳 Hindi

Toggle via the language switcher in the header.

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | Next.js 16, React 19, Tailwind CSS v4 |
| UI Components | shadcn/ui, Framer Motion |
| Backend | Convex (real-time database + functions) |
| LLM | Gemini 2.0 Flash via OpenRouter |
| Charts | Recharts |
| Deployment | Vercel (frontend), Convex Cloud (backend) |

## 📁 Project Structure

```
frontend/
├── convex/                 # Convex backend
│   ├── schema.ts          # Database schema
│   ├── agents.ts          # Agent orchestration
│   ├── agentMutations.ts  # Internal mutations
│   ├── smes.ts            # SME CRUD
│   ├── creditScores.ts    # Score storage
│   └── validators.ts      # Shared validators
├── src/
│   ├── app/               # Next.js app router
│   ├── components/        # React components
│   │   ├── dashboard.tsx  # Main dashboard
│   │   ├── agent-chat.tsx # Real-time chat
│   │   └── ...
│   ├── lib/
│   │   └── i18n.tsx       # Internationalization
│   └── types/
│       └── scoring.ts     # TypeScript types
└── ...
```

## 🔧 Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `CONVEX_DEPLOYMENT` | Convex deployment name | Yes |
| `NEXT_PUBLIC_CONVEX_URL` | Convex cloud URL | Yes |
| `OPENROUTER_API_KEY` | OpenRouter API key for Gemini | Yes |
| `ML_SERVICE_URL` | Optional ML service endpoint | No |

## 🚢 Deployment

### Vercel (Frontend)

```bash
vercel deploy
```

Set environment variables in Vercel dashboard.

### Railway (ML Service - Optional)

```bash
cd ml-service
railway deploy
```

## 📄 License

MIT

## 🏆 Hackathon

Built for [Hackathon Name] - Sustainable Finance Track

---

**Team**: GreenCredit AI
