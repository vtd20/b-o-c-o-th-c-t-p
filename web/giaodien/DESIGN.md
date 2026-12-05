---
name: Sales Insight
colors:
  surface: '#f8f9ff'
  surface-dim: '#d8dae0'
  surface-bright: '#f8f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f2f3f9'
  surface-container: '#eceef3'
  surface-container-high: '#e7e8ee'
  surface-container-highest: '#e1e2e8'
  on-surface: '#191c20'
  on-surface-variant: '#44474d'
  inverse-surface: '#2e3135'
  inverse-on-surface: '#eff0f6'
  outline: '#75777e'
  outline-variant: '#c5c6ce'
  surface-tint: '#4f5f7a'
  primary: '#000000'
  on-primary: '#ffffff'
  primary-container: '#0a1c34'
  on-primary-container: '#7584a2'
  inverse-primary: '#b7c7e7'
  secondary: '#016a61'
  on-secondary: '#ffffff'
  secondary-container: '#9defe3'
  on-secondary-container: '#0d6f66'
  tertiary: '#000000'
  on-tertiary: '#ffffff'
  tertiary-container: '#311306'
  on-tertiary-container: '#aa7866'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#d6e3ff'
  primary-fixed-dim: '#b7c7e7'
  on-primary-fixed: '#0a1c34'
  on-primary-fixed-variant: '#384762'
  secondary-fixed: '#a0f1e6'
  secondary-fixed-dim: '#84d5ca'
  on-secondary-fixed: '#00201d'
  on-secondary-fixed-variant: '#005049'
  tertiary-fixed: '#ffdbce'
  tertiary-fixed-dim: '#f3baa4'
  on-tertiary-fixed: '#311306'
  on-tertiary-fixed-variant: '#653d2d'
  background: '#f8f9ff'
  on-background: '#191c20'
  surface-variant: '#e1e2e8'
typography:
  headline-lg:
    fontFamily: Be Vietnam Pro
    fontSize: 32px
    fontWeight: '700'
    lineHeight: 40px
    letterSpacing: -0.02em
  headline-lg-mobile:
    fontFamily: Be Vietnam Pro
    fontSize: 24px
    fontWeight: '700'
    lineHeight: 32px
    letterSpacing: -0.015em
  headline-md:
    fontFamily: Be Vietnam Pro
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.015em
  headline-sm:
    fontFamily: Be Vietnam Pro
    fontSize: 18px
    fontWeight: '600'
    lineHeight: 26px
    letterSpacing: -0.01em
  title-md:
    fontFamily: Be Vietnam Pro
    fontSize: 16px
    fontWeight: '600'
    lineHeight: 24px
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  body-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 18px
  label-lg:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
  label-md:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.02em
  label-sm:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.04em
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  gutter: 1.5rem
  margin: 1.5rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 1rem
  space-lg: 1.5rem
  space-xl: 2rem
---

## Brand & Style

This design system supports **Sales Insight**, a Vietnamese B2B/enterprise predictive analytics web application.

### Brand Personality & Target Audience
- **Target Audience:** Enterprise sales directors, revenue operations (RevOps) teams, and B2B analysts in Vietnam who rely on accurate forecasting, pipeline health, and actionable data.
- **Personality:** Authoritative, trustworthy, precise, and modern. It balances executive-grade seriousness with approachable clarity for daily operational use.
- **Emotional Response:** Confidence, clarity, and control over complex sales data without visual fatigue.

### Design Style
- **Corporate / Modern** with **Minimalist** data-first discipline: Crisp white surfaces, generous breathing room around dense data tables and charts, restrained accent usage, and subtle borders paired with soft ambient shadows.

## Colors

The palette is anchored in deep authority and analytical precision, using a light, blue-tinted canvas to keep long analytical sessions comfortable.

### Core Palette
- **Primary (`#001028`):** Deep navy used for primary navigation, key headings, primary action buttons, and high-emphasis data points.
- **Secondary / Accent (`#006a61`):** Deep teal used for active states, positive predictive indicators, interactive highlights, and secondary CTAs.
- **Canvas Background (`#f8f9ff`):** Very light blue-tinted off-white for the main application background, reducing glare compared to pure white.
- **Surface (`#ffffff`):** Crisp white for elevated cards, data tables, modals, and dropdowns.
- **Border / Divider (`#e2e8f0`):** Subtle cool slate border for card edges, table row dividers, and input outlines.

### Semantic & Status Colors
- **Success:** Teal/green (`#0d9488` / `#10b981`) on soft tinted backgrounds for positive forecast variance, won deals, and healthy pipeline metrics.
- **Warning:** Amber (`#d97706`) on soft amber backgrounds for at-risk deals, pending approvals, and forecast deviations.
- **Error:** Red (`#dc2626`) on soft red backgrounds for missed targets, critical alerts, and validation errors.
- **Neutral:** Slate (`#64748b`) for inactive states, archived items, and secondary metadata.

## Typography

The typographic hierarchy pairs **Be Vietnam Pro** for headings—providing crisp Vietnamese diacritic support and modern geometric authority—with **Inter** for body copy, UI labels, and dense data tables.

### Usage Rules
- **Headings (`Be Vietnam Pro`):** Used for page titles, section headers, KPI card values, and modal titles.
- **Body & Data (`Inter`):** Used for all body text, form labels, navigation items, and tabular data. Enable `tabular-nums` (`font-variant-numeric: tabular-nums`) on all numeric columns, currency values, and KPIs to ensure vertical alignment.
- **Responsive Scaling:** `headline-lg` scales down to `headline-lg-mobile` (24px) on viewports below `768px` to preserve screen real estate.

## Layout & Spacing

A **desktop-first, 12-column fluid grid** system optimized for wide analytical dashboards, with structured reflow for tablet and mobile.

### Application Shell
- **Desktop (`>= 1024px`):** Fixed left sidebar navigation (`240px`–`260px` width) paired with a sticky top header (`64px` height) containing breadcrumbs, global search, and user profile actions. Main content sits on a 12-column fluid grid with `1.5rem` (`24px`) gutters and `1.5rem` (`24px`) outer margins.
- **Tablet (`768px` – `1023px`):** Left sidebar collapses to an icon-only rail (`72px`) or toggleable drawer; grid adapts to 8 columns with `1rem` (`16px`) gutters.
- **Mobile (`< 768px`):** Left sidebar converts to a collapsible slide-over drawer triggered from the top header. Grid stacks to 4 columns (or single-column stacked cards) with `1rem` (`16px`) margins and gutters.

## Elevation & Depth

Visual hierarchy relies on **tonal surface contrast** (`#ffffff` cards against the `#f8f9ff` canvas) reinforced by **low-contrast outlines** and **soft ambient shadows**.

- **Resting Cards & Containers:** Crisp `#ffffff` background, `1px solid #e2e8f0` border, and a subtle ambient shadow (`0 1px 3px rgba(0, 16, 40, 0.04), 0 1px 2px rgba(0, 16, 40, 0.02)`).
- **Interactive / Hover Cards:** Border shifts slightly darker (`#cbd5e1`) with a gentle lift shadow (`0 4px 12px rgba(0, 16, 40, 0.06)`).
- **Popovers, Dropdowns & Modals:** Higher elevation with `0 10px 25px -5px rgba(0, 16, 40, 0.1), 0 4px 10px -2px rgba(0, 16, 40, 0.04)` and `1px solid #e2e8f0`.

## Shapes

The design system uses a **Rounded (`2`)** shape language (`0.5rem` / `8px` base radius) to soften the enterprise data density while maintaining a structured, professional edge.

- **Buttons, Inputs & Small Controls:** `0.5rem` (`8px`) border radius.
- **Cards, Data Tables & Modals:** `1rem` (`16px`) (`rounded-lg`) for primary dashboard cards and modal containers.
- **Status Badges & Chips:** Pill-shaped (`9999px`) for instant visual distinction from rectangular input fields and cards.

## Components

### Buttons
- **Primary:** Solid `#001028` background, `#ffffff` text, `0.5rem` radius, `label-lg` typography. Hover lightens slightly to `#0a2246`.
- **Secondary / Accent:** Solid `#006a61` background, `#ffffff` text for key analytical actions (e.g., "Run Forecast").
- **Outline / Ghost:** Transparent or `#ffffff` background with `1px solid #e2e8f0` border and `#001028` text.

### Status Badges & Chips
- Pill-shaped (`9999px` radius), `label-md` typography, `0.25rem 0.625rem` padding.
- **Success:** Soft teal/green tint background with `#006a61` / `#065f46` text.
- **Warning:** Soft amber tint background with `#b45309` text.
- **Error:** Soft red tint background with `#b91c1c` text.
- **Neutral:** Soft slate tint (`#f1f5f9`) with `#475569` text.

### Cards
- `#ffffff` surface, `1px solid #e2e8f0` border, `1rem` (`16px`) radius, `1.5rem` (`24px`) internal padding.
- **KPI Cards:** Display a `label-md` title, `headline-lg` metric (with `tabular-nums`), and a compact trend badge.

### Data Tables & Lists
- Full-width within `#ffffff` card containers. Header row uses `#f8f9ff` background with `label-sm` uppercase/medium-weight `#64748b` text.
- Row dividers use `1px solid #e2e8f0`; hover state applies `#f8f9ff` row highlight.
- Generous cell padding (`0.75rem 1rem`) for scannability.

### Input Fields, Checkboxes & Radio Buttons
- **Inputs & Selects:** `#ffffff` background, `1px solid #e2e8f0` border, `0.5rem` radius, `body-md` text. Focus state applies a `2px` `#006a61` ring.
- **Checkboxes & Radios:** `1px solid #cbd5e1` border; checked state fills with `#006a61` and crisp white checkmark/dot.

### Navigation & Breadcrumbs
- **Left Sidebar:** `#001028` dark navy background with `#ffffff` / `#94a3b8` text, or `#ffffff` surface with `#006a61` active indicator pill.
- **Top Header:** `#ffffff` surface with `1px solid #e2e8f0` bottom border, housing breadcrumbs (`body-sm` muted links + `label-lg` current page) and mobile drawer trigger.