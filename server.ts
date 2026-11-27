import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI, Type } from '@google/genai';
import {
  SCENARIOS,
  analyzeBottlenecks,
  createInitialQueues,
  createInitialTickets,
  enrichTickets,
  toPublicDisplayTickets,
  transferTicketState,
} from './src/shared/queueLogic.ts';
import type {
  AiTriageInfo,
  ImpactLevel,
  NotifyChannel,
  QueueDefinition,
  QueueTicket,
  ScenarioId,
  SimulatedNotification,
  TicketStatus,
  VisitMode,
} from './src/shared/queueLogic.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const VALID_SCENARIOS = new Set<ScenarioId>(['it-support', 'hospital', 'government', 'bank']);
const VALID_IMPACTS = new Set<ImpactLevel>(['low', 'medium', 'high', 'critical']);
const VALID_VISIT_MODES = new Set<VisitMode>(['standard', 'appointment', 'walk-in', 'needs-staff-review']);
const VALID_NOTIFY = new Set<NotifyChannel>(['in-app', 'sms', 'email']);
const VALID_STATUSES = new Set<TicketStatus>([
  'waiting',
  'check-in-ready',
  'checked-in',
  'serving',
  'completed',
  'needs-staff-review',
]);

// Server-side state (seeded with realistic multi-scenario demo data)
let queues: QueueDefinition[] = createInitialQueues();
let tickets: QueueTicket[] = createInitialTickets();
let notifications: SimulatedNotification[] = [
  {
    id: 'n-seed-1',
    ticketId: 't-it-102',
    ticketCode: 'IT-102',
    scenario: 'it-support',
    channel: 'sms',
    message: 'Simulated SMS: Your turn for Hardware & Endpoint Team is next. Please check in at Counter 1.',
    timestamp: new Date(Date.now() - 2 * 60_000).toISOString(),
    kind: 'turn-near',
  },
  {
    id: 'n-seed-2',
    ticketId: 't-med-203',
    ticketCode: 'MED-203',
    scenario: 'hospital',
    channel: 'in-app',
    message: 'Staff Alert: MED-203 flagged as Needs Staff Review for immediate human intake attention.',
    timestamp: new Date(Date.now() - 3 * 60_000).toISOString(),
    kind: 'staff-review',
  },
];

let ticketSequence = 500;

function pushNotification(entry: Omit<SimulatedNotification, 'id' | 'timestamp'>) {
  notifications = [
    {
      ...entry,
      id: `n-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toISOString(),
    },
    ...notifications,
  ].slice(0, 40);
}

function buildStatePayload(scenarioFilter?: ScenarioId) {
  const enriched = enrichTickets(tickets, queues);
  const filteredQueues = scenarioFilter ? queues.filter((q) => q.scenario === scenarioFilter) : queues;
  const filteredTickets = scenarioFilter ? enriched.filter((t) => t.scenario === scenarioFilter) : enriched;
  const bottlenecks = analyzeBottlenecks(queues, tickets, scenarioFilter);
  const publicDisplay = toPublicDisplayTickets(filteredTickets);
  const filteredNotifications = scenarioFilter
    ? notifications.filter((n) => n.scenario === scenarioFilter)
    : notifications;

  return {
    queues: filteredQueues,
    allQueues: queues,
    tickets: filteredTickets,
    bottlenecks,
    publicDisplay,
    notifications: filteredNotifications,
    aiConfigured: Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim().length > 0),
    serverTime: new Date().toISOString(),
  };
}

async function runGeminiTriage(ticket: QueueTicket): Promise<AiTriageInfo> {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    return {
      status: 'unavailable',
      suggestedCategory: ticket.serviceLabel,
      suggestedQueueId: ticket.queueId,
      suggestedPriority: ticket.needsStaffReview ? 'staff-review' : ticket.impactLevel,
      staffSummary: 'AI triage unavailable (GEMINI_API_KEY is not configured in Settings > Secrets).',
      explanation: 'No server-side GEMINI_API_KEY detected; using visitor-selected queue.',
      operationalSuggestion: 'Staff can categorize, override priority, or transfer this ticket manually.',
      decisionState: 'pending',
      errorMessage: 'GEMINI_API_KEY is not configured on the server.',
    };
  }

  const scenarioQueues = queues.filter((q) => q.scenario === ticket.scenario);
  const queueListText = scenarioQueues
    .map((q) => `- "${q.id}" (${q.name}): ${q.description} [activeStaff=${q.activeStaff}, avgHandle=${q.avgHandleMinutes}m]`)
    .join('\n');

  const isHospital = ticket.scenario === 'hospital';
  const systemInstruction = isHospital
    ? [
        'You are an administrative desk intake organizer for a hospital reception desk.',
        'STRICT SAFETY RULE: NEVER diagnose medical conditions, NEVER assess clinical urgency, NEVER offer medical advice, and NEVER make clinical decisions.',
        'Only classify administrative desk routing (e.g., Scheduled Check-In, Walk-In Registration, or Needs Staff Review).',
        'Do not claim access to live EHR, hospital beds, or external systems.',
        'If the visitor selected needs-staff-review or indicates an urgent arrival, set suggestedQueueId to "hosp-staff-review" and suggestedPriority to "staff-review".',
        'Keep staffSummary, explanation, and operationalSuggestion concise (1 short sentence each).',
      ].join(' ')
    : [
        'You are an operations intake assistant for Queue Hub.',
        'Classify the customer request into the best queue from the provided list, summarize it concisely for staff, and give a short explanation and operational suggestion.',
        'Do not claim access to live external systems or real-time telemetry beyond the provided queue snapshot.',
        'Keep staffSummary, explanation, and operationalSuggestion concise (1 short sentence each).',
      ].join(' ');

  const prompt = [
    `Scenario: ${SCENARIOS[ticket.scenario].organizationName}`,
    `Available queues:\n${queueListText}`,
    `Visitor selected service: ${ticket.serviceLabel}`,
    `Visitor selected queue: ${ticket.queueId}`,
    `Visit mode: ${ticket.visitMode}`,
    `Reported impact: ${ticket.impactLevel}`,
    `Visitor request description: ${ticket.description}`,
  ].join('\n\n');

  try {
    const ai = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });

    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: prompt,
      config: {
        systemInstruction,
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            suggestedCategory: {
              type: Type.STRING,
              description: 'Short 2-4 word service category label.',
            },
            suggestedQueueId: {
              type: Type.STRING,
              description: 'Exact queue id from the provided available queues list.',
            },
            suggestedPriority: {
              type: Type.STRING,
              description: 'One of: low, medium, high, critical, staff-review.',
            },
            staffSummary: {
              type: Type.STRING,
              description: 'One-sentence operational summary for staff.',
            },
            explanation: {
              type: Type.STRING,
              description: 'Short one-sentence explanation for why this category/queue was suggested.',
            },
            operationalSuggestion: {
              type: Type.STRING,
              description: 'Short one-sentence operational preparation or capacity suggestion for staff.',
            },
          },
          required: [
            'suggestedCategory',
            'suggestedQueueId',
            'suggestedPriority',
            'staffSummary',
            'explanation',
            'operationalSuggestion',
          ],
        },
      },
    });

    const raw = (response.text ?? '{}').trim();
    const parsed = JSON.parse(raw) as Record<string, string>;

    const validQueueIds = new Set(scenarioQueues.map((q) => q.id));
    let suggestedQueueId = validQueueIds.has(parsed.suggestedQueueId)
      ? parsed.suggestedQueueId
      : ticket.queueId;

    let suggestedPriority: AiTriageInfo['suggestedPriority'] =
      parsed.suggestedPriority === 'low' ||
      parsed.suggestedPriority === 'medium' ||
      parsed.suggestedPriority === 'high' ||
      parsed.suggestedPriority === 'critical' ||
      parsed.suggestedPriority === 'staff-review'
        ? parsed.suggestedPriority
        : ticket.impactLevel;

    // Enforce hospital human-review guardrail on server
    if (isHospital && (ticket.needsStaffReview || ticket.visitMode === 'needs-staff-review')) {
      suggestedQueueId = 'hosp-staff-review';
      suggestedPriority = 'staff-review';
    }

    return {
      status: 'ready',
      suggestedCategory: String(parsed.suggestedCategory || ticket.serviceLabel).slice(0, 60),
      suggestedQueueId,
      suggestedPriority,
      staffSummary: String(parsed.staffSummary || ticket.description).slice(0, 220),
      explanation: String(parsed.explanation || 'Matched request context to team scope.').slice(0, 220),
      operationalSuggestion: String(
        parsed.operationalSuggestion || 'Review request details before calling customer.'
      ).slice(0, 220),
      decisionState: 'pending',
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unexpected Gemini API error';
    return {
      status: 'error',
      suggestedCategory: ticket.serviceLabel,
      suggestedQueueId: ticket.queueId,
      suggestedPriority: ticket.needsStaffReview ? 'staff-review' : ticket.impactLevel,
      staffSummary: 'AI triage request failed. Staff review recommended.',
      explanation: 'Upstream Gemini API call returned an error; ticket remains safely queued.',
      operationalSuggestion: 'Retry AI triage or confirm/override queue manually.',
      decisionState: 'pending',
      errorMessage: message.slice(0, 240),
    };
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '64kb' }));

  // Health endpoint
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, serverTime: new Date().toISOString() });
  });

  // Get full or scenario-filtered queue state
  app.get('/api/state', (req, res) => {
    const scenarioParam = typeof req.query.scenario === 'string' ? req.query.scenario : undefined;
    if (scenarioParam && !VALID_SCENARIOS.has(scenarioParam as ScenarioId)) {
      return res.status(400).json({ error: 'Invalid scenario parameter.' });
    }
    res.json(buildStatePayload(scenarioParam as ScenarioId | undefined));
  });

  // Join virtual queue + run server-side AI classification
  app.post('/api/tickets', async (req, res) => {
    const body = req.body ?? {};
    const scenario = body.scenario as ScenarioId;
    if (!VALID_SCENARIOS.has(scenario)) {
      return res.status(400).json({ error: 'Invalid organization scenario.' });
    }

    const displayName = typeof body.displayName === 'string' ? body.displayName.trim() : '';
    const description = typeof body.description === 'string' ? body.description.trim() : '';
    const serviceLabel = typeof body.serviceLabel === 'string' ? body.serviceLabel.trim() : '';
    const requestedQueueId = typeof body.queueId === 'string' ? body.queueId.trim() : '';
    const visitMode: VisitMode = VALID_VISIT_MODES.has(body.visitMode) ? body.visitMode : 'standard';
    const impactLevel: ImpactLevel = VALID_IMPACTS.has(body.impactLevel) ? body.impactLevel : 'medium';
    const notifyChannel: NotifyChannel = VALID_NOTIFY.has(body.notifyChannel) ? body.notifyChannel : 'in-app';

    if (!displayName || displayName.length > 48) {
      return res.status(400).json({ error: 'Please enter a short display name or initials (1–48 characters).' });
    }
    if (!description || description.length > 400) {
      return res.status(400).json({ error: 'Please enter a brief description of your request (1–400 characters).' });
    }

    const scenarioQueues = queues.filter((q) => q.scenario === scenario);
    const chosenQueue =
      scenarioQueues.find((q) => q.id === requestedQueueId) ?? scenarioQueues[0];

    if (!chosenQueue) {
      return res.status(400).json({ error: 'No queues available for selected scenario.' });
    }

    const needsStaffReview =
      scenario === 'hospital' &&
      (visitMode === 'needs-staff-review' || chosenQueue.id === 'hosp-staff-review');

    const finalQueueId = needsStaffReview ? 'hosp-staff-review' : chosenQueue.id;

    ticketSequence += 1;
    const prefix = SCENARIOS[scenario].codePrefix;
    const code = `${prefix}-${ticketSequence}`;
    const now = Date.now();

    const newTicket: QueueTicket = {
      id: `t-${now}-${ticketSequence}`,
      code,
      scenario,
      queueId: finalQueueId,
      serviceLabel: serviceLabel ? serviceLabel.slice(0, 80) : chosenQueue.name,
      displayName,
      description,
      visitMode,
      impactLevel,
      notifyChannel,
      status: needsStaffReview ? 'needs-staff-review' : 'waiting',
      needsStaffReview,
      createdAt: new Date(now).toISOString(),
      orderKey: now,
      aiTriage: {
        status: 'pending',
        suggestedCategory: serviceLabel || chosenQueue.name,
        suggestedQueueId: finalQueueId,
        suggestedPriority: needsStaffReview ? 'staff-review' : impactLevel,
        staffSummary: description,
        explanation: 'Routing request...',
        operationalSuggestion: 'Pending staff review.',
        decisionState: 'pending',
      },
    };

    // Run Gemini classification & summary on server
    const triage = await runGeminiTriage(newTicket);
    newTicket.aiTriage = triage;

    // Auto-route to AI suggested queue ONLY when customer did not explicitly lock a hospital staff-review
    // and AI returned a ready suggestion for the same scenario; staff can still override anytime.
    if (
      !needsStaffReview &&
      triage.status === 'ready' &&
      scenarioQueues.some((q) => q.id === triage.suggestedQueueId)
    ) {
      newTicket.queueId = triage.suggestedQueueId;
    }

    tickets = [...tickets, newTicket];

    const assignedQueue = queues.find((q) => q.id === newTicket.queueId);
    const enrichedState = buildStatePayload(scenario);
    const createdEnriched = enrichedState.tickets.find((t) => t.id === newTicket.id);

    pushNotification({
      ticketId: newTicket.id,
      ticketCode: newTicket.code,
      scenario,
      channel: notifyChannel,
      message: needsStaffReview
        ? `Priority intake alert: ${newTicket.code} flagged Needs Staff Review at ${assignedQueue?.name}.`
        : `Simulated ${notifyChannel.toUpperCase()}: Joined ${assignedQueue?.name} as ${newTicket.code} (Est. wait ${createdEnriched?.waitRange?.label ?? '5–10 min'}).`,
      kind: needsStaffReview ? 'staff-review' : 'joined',
    });

    return res.status(201).json({
      ticket: createdEnriched,
      state: buildStatePayload(scenario),
    });
  });

  // Retry AI triage for an existing ticket
  app.post('/api/tickets/:id/ai-triage', async (req, res) => {
    const ticket = tickets.find((t) => t.id === req.params.id);
    if (!ticket) {
      return res.status(404).json({ error: 'Ticket not found.' });
    }
    const triage = await runGeminiTriage(ticket);
    tickets = tickets.map((t) => (t.id === ticket.id ? { ...t, aiTriage: triage } : t));
    const state = buildStatePayload(ticket.scenario);
    return res.json({
      ticket: state.tickets.find((t) => t.id === ticket.id),
      state,
    });
  });

  // Update ticket status, check-in, or staff overrides
  app.patch('/api/tickets/:id', (req, res) => {
    const existing = tickets.find((t) => t.id === req.params.id);
    if (!existing) {
      return res.status(404).json({ error: 'Ticket not found.' });
    }

    const body = req.body ?? {};
    const nextStatus = body.status as TicketStatus | undefined;
    if (nextStatus && !VALID_STATUSES.has(nextStatus)) {
      return res.status(400).json({ error: 'Invalid ticket status.' });
    }

    const nextImpact = body.impactLevel as ImpactLevel | undefined;
    if (nextImpact && !VALID_IMPACTS.has(nextImpact)) {
      return res.status(400).json({ error: 'Invalid priority/impact level.' });
    }

    let updated: QueueTicket = { ...existing };

    if (nextStatus) {
      updated.status = nextStatus;
      if (nextStatus === 'checked-in') {
        updated.checkedInAt = new Date().toISOString();
      }
      if (nextStatus === 'needs-staff-review') {
        updated.needsStaffReview = true;
      } else if (nextStatus === 'waiting' || nextStatus === 'serving' || nextStatus === 'completed') {
        if (body.clearStaffReview === true) {
          updated.needsStaffReview = false;
        }
      }
    }

    if (nextImpact) {
      updated.impactLevel = nextImpact;
    }

    if (typeof body.serviceLabel === 'string' && body.serviceLabel.trim()) {
      updated.serviceLabel = body.serviceLabel.trim().slice(0, 80);
    }

    if (body.aiDecision === 'confirmed' || body.aiDecision === 'overridden') {
      updated.aiTriage = {
        ...updated.aiTriage,
        decisionState: body.aiDecision,
        suggestedCategory:
          typeof body.overrideCategory === 'string' && body.overrideCategory.trim()
            ? body.overrideCategory.trim().slice(0, 60)
            : updated.aiTriage.suggestedCategory,
        suggestedPriority:
          body.overridePriority && (VALID_IMPACTS.has(body.overridePriority) || body.overridePriority === 'staff-review')
            ? body.overridePriority
            : updated.aiTriage.suggestedPriority,
      };
    }

    tickets = tickets.map((t) => (t.id === existing.id ? updated : t));

    if (nextStatus === 'check-in-ready') {
      const qName = queues.find((q) => q.id === updated.queueId)?.name ?? updated.queueId;
      pushNotification({
        ticketId: updated.id,
        ticketCode: updated.code,
        scenario: updated.scenario,
        channel: updated.notifyChannel,
        message: `Simulated ${updated.notifyChannel.toUpperCase()}: ${updated.code}, your turn at ${qName} is approaching. Please check in now.`,
        kind: 'turn-near',
      });
    } else if (nextStatus === 'checked-in') {
      pushNotification({
        ticketId: updated.id,
        ticketCode: updated.code,
        scenario: updated.scenario,
        channel: updated.notifyChannel,
        message: `${updated.code} checked in and confirmed arrival at desk.`,
        kind: 'wait-update',
      });
    }

    return res.json({
      state: buildStatePayload(updated.scenario),
    });
  });

  // Staff transfer ticket to another queue (with place preservation option)
  app.post('/api/tickets/:id/transfer', (req, res) => {
    const existing = tickets.find((t) => t.id === req.params.id);
    if (!existing) {
      return res.status(404).json({ error: 'Ticket not found.' });
    }

    const body = req.body ?? {};
    const targetQueueId = typeof body.targetQueueId === 'string' ? body.targetQueueId : '';
    const preservePlace = body.preservePlace !== false;
    const targetQueue = queues.find((q) => q.id === targetQueueId && q.scenario === existing.scenario);

    if (!targetQueue) {
      return res.status(400).json({ error: 'Invalid target queue for this organization.' });
    }

    tickets = transferTicketState(tickets, existing.id, targetQueue.id, preservePlace);
    tickets = tickets.map((t) =>
      t.id === existing.id
        ? {
            ...t,
            aiTriage: {
              ...t.aiTriage,
              decisionState: t.aiTriage.suggestedQueueId === targetQueue.id ? 'confirmed' : 'overridden',
            },
          }
        : t
    );

    const state = buildStatePayload(existing.scenario);
    const updated = state.tickets.find((t) => t.id === existing.id);

    pushNotification({
      ticketId: existing.id,
      ticketCode: existing.code,
      scenario: existing.scenario,
      channel: existing.notifyChannel,
      message: `Simulated ${existing.notifyChannel.toUpperCase()}: ${existing.code} transferred to ${targetQueue.name}${
        preservePlace ? ' (place in line preserved)' : ''
      }. Updated position #${updated?.position ?? 1}, est. wait ${updated?.waitRange?.label ?? '2–6 min'}.`,
      kind: 'transferred',
    });

    return res.json({ ticket: updated, state });
  });

  // Staff adjust queue capacity (+1 / -1 or rebalance)
  app.patch('/api/queues/:id/capacity', (req, res) => {
    const queue = queues.find((q) => q.id === req.params.id);
    if (!queue) {
      return res.status(404).json({ error: 'Queue not found.' });
    }

    const body = req.body ?? {};
    const delta = typeof body.delta === 'number' ? body.delta : 0;
    const donorQueueId = typeof body.donorQueueId === 'string' ? body.donorQueueId : undefined;

    if (!Number.isInteger(delta) || Math.abs(delta) > 3) {
      return res.status(400).json({ error: 'Capacity delta must be a small integer.' });
    }

    const nextStaff = Math.max(1, Math.min(queue.maxStaff, queue.activeStaff + delta));
    queues = queues.map((q) => {
      if (q.id === queue.id) {
        return { ...q, activeStaff: nextStaff };
      }
      if (donorQueueId && q.id === donorQueueId && q.activeStaff > 1) {
        return { ...q, activeStaff: q.activeStaff - 1 };
      }
      return q;
    });

    const state = buildStatePayload(queue.scenario);
    const waitingTickets = state.tickets.filter((t) => t.queueId === queue.id && t.waitRange);
    const sampleTicket = waitingTickets[waitingTickets.length - 1];

    pushNotification({
      ticketId: sampleTicket?.id ?? queue.id,
      ticketCode: sampleTicket?.code ?? queue.shortCode,
      scenario: queue.scenario,
      channel: 'in-app',
      message: `Capacity updated: ${queue.name} now has ${nextStaff} active staff. Estimated wait ranges refreshed.`,
      kind: 'capacity',
    });

    return res.json({ state: buildStatePayload(queue.scenario) });
  });

  // Reset demo data cleanly
  app.post('/api/demo/reset', (req, res) => {
    const scenarioParam = typeof req.body?.scenario === 'string' ? req.body.scenario : undefined;
    queues = createInitialQueues();
    tickets = createInitialTickets();
    ticketSequence = 500;
    notifications = [
      {
        id: `n-reset-${Date.now()}`,
        ticketId: 't-it-102',
        ticketCode: 'IT-102',
        scenario: 'it-support',
        channel: 'sms',
        message: 'Demo data reset. Ready to walk through customer check-in and staff routing.',
        timestamp: new Date().toISOString(),
        kind: 'wait-update',
      },
    ];
    return res.json({
      state: buildStatePayload(
        scenarioParam && VALID_SCENARIOS.has(scenarioParam as ScenarioId)
          ? (scenarioParam as ScenarioId)
          : undefined
      ),
    });
  });

  // Vite dev middleware vs production static assets
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Queue Hub server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Queue Hub server:', err);
  process.exit(1);
});
