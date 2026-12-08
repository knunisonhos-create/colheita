import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const SOUNDTRACK_MODEL = 'gemini-4-hydrogen';

function createAiClient() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY não configurada no ambiente do servidor.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const soundtrackSchema = {
  type: Type.OBJECT,
  properties: {
    title: {
      type: Type.STRING,
      description: 'Short cozy Portuguese title for this pastoral farm soundtrack.',
    },
    mood: {
      type: Type.STRING,
      description: 'Short Portuguese description of the peaceful farm mood and instruments.',
    },
    bpm: {
      type: Type.INTEGER,
      description: 'Tempo in beats per minute between 68 and 86 for peaceful farm work.',
    },
    keyName: {
      type: Type.STRING,
      description: 'Musical key such as Sol Maior, Do Maior, Fa Maior, or Re Maior.',
    },
    timbre: {
      type: Type.STRING,
      description: 'Lead timbre: flute, harmonica, or kalimba.',
    },
    bars: {
      type: Type.ARRAY,
      description: 'Exactly 12 cohesive 4/4 bars forming a soothing, warm, loopable country/farm piece.',
      items: {
        type: Type.OBJECT,
        properties: {
          chordName: {
            type: Type.STRING,
            description: 'Chord label such as G, Em7, Cmaj7, D6, Am7.',
          },
          bassMidi: {
            type: Type.INTEGER,
            description: 'Warm upright bass root MIDI note between 38 and 52.',
          },
          chordMidis: {
            type: Type.ARRAY,
            description: '4 warm mid-register MIDI notes (between 52 and 72) for acoustic guitar and pad.',
            items: { type: Type.INTEGER },
          },
          guitarPattern: {
            type: Type.ARRAY,
            description: '8 eighth-note pluck indices into chordMidis (0..3, or -1 for gentle rest).',
            items: { type: Type.INTEGER },
          },
          melody: {
            type: Type.ARRAY,
            description: 'Spacious lyrical melody notes in this bar (2 to 5 notes per bar).',
            items: {
              type: Type.OBJECT,
              properties: {
                step: {
                  type: Type.INTEGER,
                  description: 'Eighth-note position in bar from 0 to 7.',
                },
                midi: {
                  type: Type.INTEGER,
                  description: 'Warm melody MIDI note between 62 and 81 in the chord scale.',
                },
                dur: {
                  type: Type.INTEGER,
                  description: 'Note duration in eighth-notes from 1 to 5.',
                },
                vel: {
                  type: Type.NUMBER,
                  description: 'Soft musical velocity between 0.45 and 0.9.',
                },
              },
              required: ['step', 'midi', 'dur', 'vel'],
            },
          },
        },
        required: ['chordName', 'bassMidi', 'chordMidis', 'guitarPattern', 'melody'],
      },
    },
  },
  required: ['title', 'mood', 'bpm', 'keyName', 'timbre', 'bars'],
};

interface MelodyEvent {
  step: number;
  midi: number;
  dur: number;
  vel: number;
}

interface BarScore {
  chordName: string;
  bassMidi: number;
  chordMidis: number[];
  guitarPattern: number[];
  melody: MelodyEvent[];
}

interface SoundtrackScore {
  title: string;
  mood: string;
  bpm: number;
  keyName: string;
  timbre: string;
  bars: BarScore[];
  generatedAt: string;
  model: string;
}

function clamp(n: number, min: number, max: number) {
  return Math.max(min, Math.min(max, n));
}

function sanitizeScore(raw: unknown): SoundtrackScore {
  const data = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const rawBars = Array.isArray(data.bars) ? data.bars : [];
  if (rawBars.length === 0) {
    throw new Error('A IA não retornou compassos musicais válidos.');
  }

  const bars: BarScore[] = rawBars.slice(0, 16).map((b) => {
    const bar = (b && typeof b === 'object' ? b : {}) as Record<string, unknown>;
    const chordMidisRaw = Array.isArray(bar.chordMidis) ? bar.chordMidis : [60, 64, 67, 71];
    const chordMidis = chordMidisRaw
      .slice(0, 4)
      .map((m) => clamp(Math.round(Number(m) || 60), 48, 76));
    while (chordMidis.length < 4) {
      chordMidis.push(chordMidis[chordMidis.length - 1] || 64);
    }

    const patternRaw = Array.isArray(bar.guitarPattern) ? bar.guitarPattern : [0, 1, 2, 1, 3, 2, 1, 2];
    const guitarPattern: number[] = [];
    for (let i = 0; i < 8; i++) {
      const idx = Number(patternRaw[i] ?? (i % 4));
      guitarPattern.push(idx < 0 ? -1 : clamp(Math.round(idx), 0, 3));
    }

    const melodyRaw = Array.isArray(bar.melody) ? bar.melody : [];
    const melody: MelodyEvent[] = melodyRaw
      .map((ev) => {
        const note = (ev && typeof ev === 'object' ? ev : {}) as Record<string, unknown>;
        return {
          step: clamp(Math.round(Number(note.step) || 0), 0, 7),
          midi: clamp(Math.round(Number(note.midi) || 67), 60, 84),
          dur: clamp(Math.round(Number(note.dur) || 2), 1, 6),
          vel: clamp(Number(note.vel) || 0.7, 0.35, 0.95),
        };
      })
      .sort((a, b) => a.step - b.step);

    return {
      chordName: typeof bar.chordName === 'string' ? bar.chordName.slice(0, 12) : 'G',
      bassMidi: clamp(Math.round(Number(bar.bassMidi) || 43), 36, 55),
      chordMidis,
      guitarPattern,
      melody,
    };
  });

  const timbreRaw = typeof data.timbre === 'string' ? data.timbre.toLowerCase() : 'flute';
  const timbre = ['flute', 'harmonica', 'kalimba'].includes(timbreRaw) ? timbreRaw : 'flute';

  return {
    title: typeof data.title === 'string' && data.title.trim() ? data.title.trim().slice(0, 60) : 'Brisa da Colheita',
    mood: typeof data.mood === 'string' && data.mood.trim() ? data.mood.trim().slice(0, 100) : 'Violão campestre e flauta suave',
    bpm: clamp(Math.round(Number(data.bpm) || 76), 68, 86),
    keyName: typeof data.keyName === 'string' && data.keyName.trim() ? data.keyName.trim().slice(0, 24) : 'Sol Maior',
    timbre,
    bars,
    generatedAt: new Date().toISOString(),
    model: SOUNDTRACK_MODEL,
  };
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.post('/api/soundtrack/compose', async (req, res) => {
    try {
      const season = typeof req.body?.season === 'string' ? req.body.season : 'Primavera';
      const vibe = typeof req.body?.vibe === 'string' ? req.body.vibe : 'trabalho tranquilo na fazenda';
      const seedHint = Math.floor(Math.random() * 10000);

      const ai = createAiClient();
      const prompt = [
        'Compose a deeply peaceful, warm, cohesive 12-bar instrumental soundtrack loop for a cozy pixel-art farming and cargo-train game ("Trem da Colheita").',
        `Current in-game season: ${season}. Mood context: ${vibe}. Creative variation seed: ${seedHint}.`,
        'Musical goals:',
        '- Evoke gentle morning/afternoon rural farm labor, sunlit crops swaying, wooden wagons, and calm acoustic warmth (inspired by cozy pastoral homestead music).',
        '- Choose ONE warm major or mixolydian key (e.g., G major, D major, F major, or C major) and keep ALL bassMidi, chordMidis, and melody notes strictly harmonious in that key.',
        '- Use a natural 12-bar progression that resolves cleanly back to bar 1 so the loop is seamless (for example I - V/7 - vi - IV - I - IV - ii7 - V7sus4 - I - vi - IV - V7).',
        '- Keep guitarPattern gentle and flowing (mostly 0, 1, 2, 1, 3, 2, 1, 2 with occasional -1 rests for breathing room).',
        '- Make the melody lyrical, unhurried, and singing (2 to 4 well-spaced notes per bar, longer durations 2-4 eighth-notes, smooth stepwise intervals and warm 3rds/5ths, leaving space in bars 4, 8, and 12 to breathe).',
        '- Vary the key, timbre (flute, harmonica, or kalimba), chord voicings, and melody motif according to the season and variation seed.',
      ].join('\n');

      const attempts = [
        { model: SOUNDTRACK_MODEL, useThinking: true },
        { model: 'gemini-3.1-flash-lite', useThinking: false },
      ];

      let response: Awaited<ReturnType<typeof ai.models.generateContent>> | null = null;
      let usedModel = SOUNDTRACK_MODEL;
      let lastErr: unknown = null;

      for (let i = 0; i < attempts.length; i++) {
        const attempt = attempts[i];
        try {
          usedModel = attempt.model;
          response = await ai.models.generateContent({
            model: attempt.model,
            contents: prompt,
            config: {
              systemInstruction:
                'You are a pastoral video game composer specializing in cozy acoustic folk music (acoustic fingerstyle guitar, upright bass, wooden flute, harmonica, kalimba). Output strictly valid JSON matching the schema.',
              responseMimeType: 'application/json',
              responseSchema: soundtrackSchema,
              ...(attempt.useThinking ? { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } } : {}),
            },
          });
          break;
        } catch (err) {
          lastErr = err;
          const msg = err instanceof Error ? err.message : String(err);
          const isTransient = /\b(503|429|UNAVAILABLE|RESOURCE_EXHAUSTED)\b/i.test(msg);
          if (!isTransient || i === attempts.length - 1) {
            throw err;
          }
          await new Promise((r) => setTimeout(r, 700 * (i + 1)));
        }
      }

      if (!response) {
        throw lastErr ?? new Error('Falha ao compor trilha sonora.');
      }

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        return res.status(502).json({ error: 'Resposta vazia do modelo ao compor a trilha sonora.' });
      }

      const parsed = JSON.parse(rawText);
      const score = sanitizeScore(parsed);
      score.model = usedModel;
      return res.json(score);
    } catch (err: unknown) {
      const rawMessage = err instanceof Error ? err.message : 'Erro desconhecido ao gerar trilha sonora.';
      let friendly = rawMessage;
      try {
        const parsedErr = JSON.parse(rawMessage);
        if (parsedErr?.error?.message) friendly = parsedErr.error.message;
      } catch {}
      const statusMatch = rawMessage.match(/\b(400|401|403|404|429|503)\b/);
      const status = statusMatch ? Number(statusMatch[1]) : 500;
      console.error('[soundtrack/compose] error:', friendly);
      return res.status(status).json({ error: friendly });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Trem da Colheita server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
