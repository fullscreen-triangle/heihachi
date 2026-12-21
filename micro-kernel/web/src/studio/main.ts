/**
 * Heihachi Studio, in the browser.
 *
 * Opened by the studio executable with the token in the URL fragment, so
 * there is nothing to pair. Three columns, as in VS Code with a chat: the
 * project's files on the left, the chat (and any open file) in the middle,
 * the DAW on the right. The kernel renders, measures, checks and records;
 * the page draws what it says.
 */

import './styles.css';
import { el, clear } from './dom';
import { Api, ApiError } from './api';
import { setPlanContext, setupLanguages } from './monaco';
import { Looper, type LoopRegion } from './loop';
import { PlanPlayer } from './plan';
import { Player } from './player';
import { Store } from './store';
import { ChatTab } from './views/assistant';
import { ArrangeTab } from './views/arrange';
import { ChartsTab } from './views/charts';
import { explorer, importDialog } from './views/explorer';
import { FileTab } from './views/fileTab';
import { MixerTab } from './views/mixer';
import { PadTab } from './views/pad';
import { SetTab } from './views/set';
import { graphView, marginsPanel, outputPanel, problemsPanel, rendersView } from './views/panels';
import { tagsView } from './views/tags';
import { LibraryTab } from './views/library';
import { ProfileTab } from './views/profile';
import { ShapeTab } from './views/shape';
import { Ribbons } from './ribbons';
import { ExamplesTab } from './views/examples';
import { quitPage, settingsDialog, welcomeDialog } from './views/settings';
import { button, icon, Workbench } from './workbench';

function fatal(title: string, detail: string) {
  const app = document.getElementById('app')!;
  clear(app);
  app.append(
    el('div', { class: 'fatal' }, [
      el('h1', {}, [title]),
      el('p', {}, [detail]),
      el('p', { class: 'muted' }, ['Start Heihachi Studio from its shortcut: it opens this page already paired.']),
    ]),
  );
}

async function main() {
  let api: Api;
  try {
    api = new Api();
  } catch {
    fatal('Not paired', "This page was opened without the studio's token.");
    return;
  }
  const store = new Store(api);
  try {
    await store.loadAll();
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) {
      fatal('Not paired', 'The studio was restarted since this page was opened, so its token changed.');
    } else fatal('The studio is not answering', (e as Error).message);
    return;
  }

  setupLanguages();
  const wb = new Workbench(document.getElementById('app')!);
  const player = new Player(store);
  const plans = new PlanPlayer(store, player);
  const looper = new Looper(store, player);
  // a plan and a loop never play at once
  plans.onChange(() => {
    if (plans.playing || plans.rendering) looper.stop();
  });
  // A render is played only while it is still the session. After a mute, a
  // solo, a fader move or an edit, Play plays the session as it is (loop.ts).
  const renderIsCurrent = (): boolean => {
    const rev = store.latest()?.revision;
    if (!rev) return false;
    const u = store.unheard(rev);
    return Array.isArray(u) && u.length === 0;
  };
  player.live = (seconds) => {
    if (!store.session || renderIsCurrent()) return false;
    plans.stop();
    void looper.run(seconds);
    return true;
  };
  player.onSeek = (seconds) => {
    if (looper.running) void looper.run(seconds);
  };
  // a change while a render plays: the session takes over where the song is
  store.on('session', () => {
    if (!player.audio.paused && player.source === 'render' && !looper.playing && !renderIsCurrent()) void looper.run(player.position());
  });
  /** What L loops: what you point at, else the section under the playhead,
   * else the 4 bars from it. Always whole bars. */
  const loopTarget = (): LoopRegion | null => {
    const s = store.session;
    if (!s) return null;
    const p = store.pointer;
    if (p?.start !== undefined) {
      const [from, to] = looper.barsOf(p.start, p.end ?? p.start + store.barSeconds);
      return { from, to, label: p.label };
    }
    const bar = Math.floor(store.playhead / store.barSeconds + 1e-6);
    const sec = (s.sections ?? []).find((x) => bar >= x.start_bar && bar < x.end_bar);
    if (sec) return { from: sec.start_bar + 1, to: sec.end_bar, label: sec.name };
    return { from: bar + 1, to: bar + 4, label: `bars ${bar + 1}–${bar + 4}` };
  };
  const toggleLoop = () => {
    if (looper.playing && !store.pointer) return looper.stop();
    const r = loopTarget();
    if (r) {
      plans.stop();
      void looper.toggle(r);
    }
  };
  const planContext = () => setPlanContext((store.session?.tracks ?? []).map((t) => ({ id: t.id, name: t.name })), (store.session?.buses ?? []).map((b) => b.id));
  store.on('session', planContext);
  planContext();
  const playPlan = async (source: string, name: string) => {
    try {
      return await plans.renderAndPlay(source, name);
    } catch (e) {
      store.say(`plan: ${(e as Error).message}`, 'error');
      throw e;
    }
  };
  FileTab.playPlan = async (path, source) => {
    await playPlan(source, path).catch(() => {});
  };

  // ── the middle column: chat and files ────────────────────────────────
  const openFile = async (path: string, line?: number) => {
    const existing = wb.center.find(`file:${path}`) as FileTab | undefined;
    if (existing) {
      wb.center.activate(existing);
      if (line) existing.reveal(line);
      return existing;
    }
    try {
      const { source } = await api.readFile(path);
      const tab = wb.center.open(new FileTab(wb, store, path, source)) as FileTab;
      if (line) setTimeout(() => tab.reveal(line), 50);
      return tab;
    } catch (e) {
      // a proposal for a file that does not exist yet
      if ((e as ApiError).status === 404) return wb.center.open(new FileTab(wb, store, path, '')) as FileTab;
      store.say(`could not open ${path}: ${(e as Error).message}`, 'error');
      return null;
    }
  };
  const exampleNow = () => {
    const sel = store.exampleSel;
    const ex = sel && store.examples.find((e) => e.slug === sel.slug);
    if (!ex) return {};
    const r = ex.regions.find((x) => x.id === sel?.region);
    return {
      example_open: {
        example: ex.slug,
        name: ex.name,
        regions: ex.regions.map((x) => ({ id: x.id, label: x.label, alone: !!x.alone, from: x.start, to: x.end, note: x.note })),
        hits: ex.hits.filter((h) => !h.suggested).length,
        ...(r ? { selected_region: r.id } : {}),
      },
    };
  };
  const pointing = () => {
    const p = store.pointer;
    if (!p) return exampleNow();
    return {
      pointing_at: {
        label: p.label,
        entities: (p.entities ?? []).map((id) => ({ id, tags: store.tagsOf(id) })),
        tracks: p.tracks,
        seconds: [p.start, p.end],
        bars: p.start !== undefined ? [Math.floor(p.start / store.barSeconds) + 1, Math.ceil((p.end ?? p.start) / store.barSeconds)] : undefined,
        note: 'what the user is pointing at in the arrangement; "this" means it. Pass their words to resolve.',
      },
      ...exampleNow(),
    };
  };
  const chat = new ChatTab(store, player, {
    context: () => {
      const t = wb.center.active;
      if (t instanceof FileTab) {
        return {
          open_file: t.path,
          language: t.language,
          content: t.source.length > 20000 ? `${t.source.slice(0, 20000)}\n-- (truncated)` : t.source,
          diagnostics: t.diagnostics(),
          ...pointing(),
        };
      }
      const sample = wb.daw.active === libraryTab ? libraryTab.current() : null;
      return {
        open_view: `chat; the DAW shows ${wb.daw.active?.title ?? 'nothing'}`,
        ...(sample ? { sample_selected: { id: sample.id, kind: sample.kind, family: sample.family, part: sample.part, tempo: sample.tempo, tags: libraryTab.tagsOf(sample.id) } } : {}),
        ...pointing(),
      };
    },
    propose: async (path, source) => {
      const tab = await openFile(path);
      tab?.replace(source);
    },
    fileWritten: (path, content) => (wb.center.find(`file:${path}`) as FileTab | undefined)?.setSaved(content),
    playPlan,
    playReport: (report) => plans.play(report),
  });
  wb.center.open(chat);

  // ── the third column: the DAW ────────────────────────────────────────
  const openPad = () => {
    wb.toggleDaw(true);
    wb.daw.open(wb.daw.find('pad') ?? new PadTab(store));
  };
  const arrange = new ArrangeTab(store, player, openPad, looper);
  const openArrange = () => wb.daw.open(arrange);
  const openMixer = () => wb.daw.open(wb.daw.find('mixer') ?? new MixerTab(store));
  const openCharts = () => wb.daw.open(wb.daw.find('charts') ?? new ChartsTab(store, player));
  const examplesTab = new ExamplesTab(store, plans, player);
  const libraryTab = new LibraryTab(store);
  const openLibrary = () => {
    wb.toggleDaw(true);
    wb.daw.open(libraryTab);
  };
  const openExamples = () => {
    wb.toggleDaw(true);
    wb.daw.open(examplesTab);
  };
  // the profile: the track as slots to fill, and the plans under them
  const profileTab = new ProfileTab(store, {
    playPlan: (source, name) => playPlan(source, name),
    openFile: (p, line) => void openFile(p, line),
    samplePlan: (bars, taken) => libraryTab.planFor(bars, taken),
  });
  const openProfile = () => {
    wb.toggleDaw(true);
    wb.daw.open(profileTab);
  };
  // the shape: what is selected as a solid, its chain as cuts on it
  const shapeTab = new ShapeTab(store, {
    libraryMake: (ent, bars, taken) => libraryTab.makeFor(ent, bars, taken),
    openProfile,
  });
  const openShape = () => {
    wb.toggleDaw(true);
    wb.daw.open(shapeTab);
    shapeTab.el.focus({ preventScroll: true });
  };
  // ribbons: the selected thing joined to its other faces, across the columns
  const ribbons = new Ribbons(store, wb.root);
  ribbons.provide((ent) => (wb.daw.active === arrange ? arrange.anchors(ent) : []));
  ribbons.provide((ent) => (wb.center.active instanceof FileTab ? wb.center.active.anchors(ent) : []));
  // drop audio anywhere: it becomes an example
  const audio = /\.(wav|mp3|flac|ogg|oga|m4a|mp4|aac|aif|aiff|caf)$/i;
  window.addEventListener('dragover', (e) => {
    if ([...(e.dataTransfer?.items ?? [])].some((i) => i.kind === 'file')) {
      e.preventDefault();
      document.body.classList.add('dropping');
    }
  });
  window.addEventListener('dragleave', (e) => {
    if (!e.relatedTarget) document.body.classList.remove('dropping');
  });
  window.addEventListener('drop', (e) => {
    document.body.classList.remove('dropping');
    const files = [...(e.dataTransfer?.files ?? [])].filter((f) => audio.test(f.name));
    if (!files.length) return;
    e.preventDefault();
    openExamples();
    void examplesTab.add(files);
  });
  openMixer();
  openArrange();
  // a project that has a profile opens on it: filling its slots is the work
  void store.loadProfile().then(() => {
    if (store.profile?.exists) wb.daw.open(profileTab);
  });
  wb.daw.setEmpty(el('div', { class: 'welcome-inner' }, [button('Arrange', openArrange, { cls: 'btn big', icon: 'arrange' })]));

  // ── side views and panel ─────────────────────────────────────────────
  const explorerView = explorer(store, {
    openFile: (p) => void openFile(p),
    openBounce: (rev) => {
      player.load(rev);
      void player.play();
    },
  });
  explorerView.actions?.unshift(
    button('', () => void setReference(), { cls: 'icon-btn', icon: 'reference', title: 'Set the reference master (the finished record to compare with)' }),
  );
  wb.addView(explorerView);
  wb.addView(rendersView(store, player, () => openCharts()));
  wb.addView(graphView(store));
  wb.addView(
    tagsView(store, () => {
      wb.toggleDaw(true);
      openArrange();
    }),
  );
  wb.addAction('chat', 'Chat', 'assistant', () => {
    wb.center.activate(chat);
    chat.focus();
  });
  wb.addAction('profile', 'Profile: the track as slots to fill, and the plans under them', 'profile', openProfile);
  wb.addAction('shape', 'Shape (D): what is selected as a solid, and its chain as cuts you drag on it', 'shape', openShape);
  wb.addAction('arrange', 'Arrange', 'arrange', () => {
    wb.toggleDaw(true);
    openArrange();
  });
  wb.addAction('mixer', 'Mixer', 'mixer', () => {
    wb.toggleDaw(true);
    openMixer();
  });
  wb.addAction('pad', 'Effect pad: play effects on a track with the touchpad, then print them into it', 'pad', openPad);
  wb.addAction('set', 'Set: whole tracks on decks, written as a .mix program (machtig)', 'set', () => {
    wb.toggleDaw(true);
    wb.daw.open(wb.daw.find('set') ?? new SetTab(store));
  });
  wb.addAction('examples', 'Examples: reference audio to mark up and match', 'reference', openExamples);
  wb.addAction('samples', 'Samples: listen through your sample folders quickly and tag them', 'samples', openLibrary);
  wb.addAction('charts', 'Charts (spectacular)', 'charts', () => {
    wb.toggleDaw(true);
    openCharts();
  });
  wb.addAction('daw', 'Show or hide the DAW column', 'daw', () => wb.toggleDaw(), true);
  wb.addAction('import', 'Import stems as a new project', 'import', () => importDialog(store), true);
  wb.showView('explorer');

  const reveal = (path: string, line: number) => void openFile(path, line);
  wb.addPanel(problemsPanel(store, reveal));
  wb.addPanel(marginsPanel(store, reveal));
  wb.addPanel(outputPanel(store));
  for (const t of ['diagnostics', 'margins'] as const) store.on(t, () => wb.drawPanelTabs());

  async function setReference() {
    const cur = store.session?.reference?.file ?? '';
    const file = prompt('Reference master: the full path of a WAV file (empty to clear)', cur);
    if (file === null) return;
    try {
      await api.setReference(file.trim());
      await store.loadSession();
      await store.loadReference();
      store.say(file.trim() ? `reference set: ${file.trim()}` : 'reference cleared');
    } catch (e) {
      store.say(`reference: ${(e as Error).message}`, 'error');
    }
  }

  // ── title bar: project, transport, A/B, render ───────────────────────
  const projectName = el('span', { class: 'tb-project' });
  const keep = el('select', { class: 'tb-keep', title: 'What a render keeps on disk; everything is measured either way' }) as HTMLSelectElement;
  for (const [v, l] of [['buses', 'keep master + buses'], ['master', 'keep master'], ['all', 'keep everything']]) keep.append(el('option', { value: v }, [l]));
  const progress = el('div', { class: 'tb-progress' }, [el('div', { class: 'bar' })]);
  const renderBtn = button('Render', () => void doRender(), { cls: 'btn primary', icon: 'render', title: 'Render and measure the mix (F5)' });
  const playBtn = button('', () => (looper.playing ? looper.stop() : plans.playing ? plans.stop() : player.toggle()), { cls: 'icon-btn tb', icon: 'play', title: 'Play / pause (Space)' });
  const stopBtn = button('', () => {
    looper.stop();
    plans.stop();
    player.stop();
  }, { cls: 'icon-btn tb', icon: 'stop', title: 'Stop' });
  const loopBtn = button('', toggleLoop, {
    cls: 'icon-btn tb',
    icon: 'loop',
    title: 'Loop (L): what you point at, else the section under the playhead, else four bars from it. Or drag across the bar numbers in Arrange to loop those bars. The loop plays the mix as it is now: a mute, solo or fader move is heard on its next round. Double-click a section to loop it.',
  });
  // a loop playing: its bars, and whether a new take is rendering
  const loopChip = el('span', { class: 'tb-plan' });
  looper.onChange(() => {
    clear(loopChip);
    loopBtn.classList.toggle('on', looper.playing);
    const r = looper.region;
    if (!r) {
      if (looper.running) {
        loopChip.append(
          el('span', { class: `chip plan${looper.updating ? ' busy' : ''}`, title: 'Playing the session as it is now, a few bars at a time: a mute, a solo, a fader move or an edit is heard within about a second. Render (F5) measures the mix and keeps it as a revision.' }, [
            `▶ the mix as it is${looper.updating ? ' · rendering…' : ''}`,
          ]),
        );
      }
      drawUnheard();
      return;
    }
    const x = el('button', { class: 'chip-x', title: 'Stop the loop (L)' }, ['■']);
    x.addEventListener('click', () => looper.stop());
    const bars = r.from === r.to ? `bar ${r.from}` : `bars ${r.from}–${r.to}`;
    loopChip.append(
      el('span', { class: `chip plan${looper.updating ? ' busy' : ''}`, title: 'The loop hears the mix as it is now: change a mute, solo or fader and the next take has it.' }, [
        `⟳ ${/^bars? \d/.test(r.label) ? '' : `${r.label} · `}${bars}${looper.updating ? ' · rendering…' : ''}`,
        x,
      ]),
    );
    drawUnheard();
  });
  // what the render playing did not hear: a change since it was made
  const unheardChip = el('span', { class: 'tb-unheard' });
  const drawUnheard = () => {
    clear(unheardChip);
    if (looper.playing || player.source !== 'render') return;
    const rev = player.revision ?? store.latest()?.revision;
    if (!rev) return;
    const u = store.unheard(rev);
    if (!Array.isArray(u) || !u.length) return;
    const b = el('button', {
      class: 'chip warn',
      title: `Since the render ${rev}:\n· ${u.slice(0, 30).join('\n· ')}${u.length > 30 ? `\n… and ${u.length - 30} more` : ''}\n\nPlay and Loop hear them: they play the session as it is. Click to render (F5), which measures the mix and keeps it as a revision.`,
    }, [`${u.length} change${u.length === 1 ? '' : 's'} since ${rev}`]);
    b.addEventListener('click', () => void doRender());
    unheardChip.append(b);
  };
  store.on('session', drawUnheard);
  store.on('renders', drawUnheard);
  player.onChange(drawUnheard);
  // a plan playing: its name, the pass and the loop
  const planChip = el('span', { class: 'tb-plan' });
  plans.onChange(() => {
    clear(planChip);
    if (plans.rendering) {
      planChip.append(el('span', { class: 'chip' }, [`rendering ${plans.rendering.split('/').pop()}…`]));
      return;
    }
    const r = plans.report;
    const n = plans.now;
    if (!r || !n) return;
    const p = r.passes[n.pass];
    const x = el('button', { class: 'chip-x', title: 'Stop the plan' }, ['■']);
    x.addEventListener('click', () => plans.stop());
    planChip.append(
      el('span', { class: 'chip plan', title: p.summary ?? '' }, [
        `▶ ${r.name} · pass ${n.pass + 1}/${r.passes.length} “${p.name}” · ${n.of ? `${n.loop}/${n.of}` : `loop ${n.loop}`}`,
        x,
      ]),
    );
  });
  const openSettings = () => settingsDialog(store, () => void chat.loadProviders());
  const settingsBtn = button('', openSettings, { cls: 'icon-btn tb', icon: 'key', title: 'Settings: assistant keys' });
  const quitBtn = button('', async () => {
    if (!confirm('Quit Heihachi Studio?')) return;
    looper.stop();
    plans.stop();
    player.stop();
    try {
      await api.quit();
      quitPage();
    } catch (e) {
      store.say(`quit: ${(e as Error).message}`, 'warn');
    }
  }, { cls: 'icon-btn tb', icon: 'power', title: 'Quit the studio' });
  const clock = el('span', { class: 'tb-clock' }, ['0:00.0']);
  const abBtn = button('', () => player.ab(), { cls: 'btn small ab', title: 'A/B: switch between your render and the reference at the same moment (A)' });
  wb.titlebar.append(
    el('span', { class: 'tb-logo' }, [
      el('img', { class: 'tb-mark', src: document.querySelector<HTMLLinkElement>('link[rel="icon"]')?.href ?? '', alt: '' }),
      'HEIHACHI',
    ]),
    projectName,
    el('span', { class: 'grow' }),
    stopBtn,
    playBtn,
    loopBtn,
    clock,
    planChip,
    loopChip,
    abBtn,
    unheardChip,
    el('span', { class: 'sep' }),
    keep,
    renderBtn,
    progress,
    el('span', { class: 'grow' }),
    settingsBtn,
    quitBtn,
  );
  // first run: nothing imported yet
  if (!store.session?.tracks.length && !sessionStorage.getItem('welcomed')) {
    sessionStorage.setItem('welcomed', '1');
    setTimeout(() => welcomeDialog(store, openSettings), 300);
  }
  const drawTitle = () => {
    const s = store.session;
    const len = store.songLength();
    projectName.textContent = store.info?.project
      ? `${store.info.project}${s ? `  ·  ${s.tracks.length} stems${s.reference ? ' + reference' : ''} · ${s.tempo} BPM · ${Math.floor(len / 60)}:${String(Math.round(len % 60)).padStart(2, '0')}` : ''}`
      : 'no project';
  };
  const drawAB = () => {
    clear(abBtn);
    const src = player.source;
    abBtn.append(icon(src === 'reference' ? 'reference' : 'render', 14), el('span', {}, [
      src === 'reference' ? 'reference' : src === 'stem' ? 'stem' : player.revision ? `render ${player.revision}` : 'render',
    ]));
    abBtn.classList.toggle('ref', src === 'reference');
  };
  player.onChange(drawAB);
  drawAB();
  store.on('info', drawTitle);
  store.on('session', drawTitle);
  drawTitle();
  store.on('playhead', () => {
    const t = store.playhead;
    clock.textContent = `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`;
    playBtn.replaceChildren(icon(store.playing ? 'pause' : 'play'));
  });

  async function doRender() {
    if (store.progress) return;
    try {
      const r = await api.render(keep.value as 'master' | 'buses' | 'all');
      store.progress = { revision: r.revision, fraction: 0 };
      store.emit('render-progress');
      watchRender();
    } catch (e) {
      store.say(`render: ${(e as Error).message}`, 'error');
    }
  }

  // A render ends with one live message. A tab that was reconnecting or fell
  // behind at that moment never hears it: the loader stays and the new master
  // is never loaded. So while a render shows as running, the page also asks
  // the kernel, and asks again whenever the connection comes back.
  let announced: string | null = null;
  const renderDone = (revision: string, rep?: { elapsed_ms: number; margins: { state: string }[] }) => {
    store.progress = null;
    store.emit('render-progress');
    if (announced === revision) return;
    announced = revision;
    void store.loadRenders().then(() => {
      const r = rep ?? store.renders.find((x) => x.revision === revision);
      if (r) {
        const out = r.margins.filter((m) => m.state === 'outside').length;
        store.say(`rendered ${revision} in ${(r.elapsed_ms / 1000).toFixed(1)} s · ${r.margins.length} margins, ${out} outside`);
      }
      void store.loadMargins();
      if (player.source !== 'reference') player.load(revision);
    });
    void store.loadTree();
    store.loadLinks();
  };
  let watching = 0;
  const checkRender = async () => {
    try {
      const st = await api.renderStatus();
      if (st.rendering) {
        const rev = st.progress?.revision;
        if (rev) {
          store.progress = { revision: rev, fraction: Math.max(Number(st.progress?.fraction ?? 0), store.progress?.fraction ?? 0) };
          store.emit('render-progress');
        }
        return true;
      }
      if (store.progress) {
        const rev = store.progress.revision;
        await store.loadRenders();
        if (store.renders.some((x) => x.revision === rev)) renderDone(rev);
        else {
          store.progress = null;
          store.emit('render-progress');
          store.say(`render ${rev} stopped without a result; see the output panel`, 'warn');
        }
      }
    } catch {
      return true; // the kernel is unreachable for now: keep asking
    }
    return false;
  };
  function watchRender() {
    if (watching) return;
    watching = window.setInterval(() => {
      void checkRender().then((running) => {
        if (!running && watching) {
          window.clearInterval(watching);
          watching = 0;
        }
      });
    }, 4000);
  }
  store.on('render-progress', () => {
    const p = store.progress;
    progress.classList.toggle('on', !!p);
    (progress.firstChild as HTMLElement).style.width = `${Math.round((p?.fraction ?? 0) * 100)}%`;
    renderBtn.toggleAttribute('disabled', !!p);
    statusRender.textContent = p ? `rendering ${p.revision} ${Math.round(p.fraction * 100)}%` : '';
  });

  // ── status bar ───────────────────────────────────────────────────────
  const statusConn = el('span', { class: 'sb-item' });
  const statusRecord = el('span', { class: 'sb-item', title: "The runtime graph's monotone record" });
  const statusRender = el('span', { class: 'sb-item' });
  const statusMaster = el('span', { class: 'sb-item', title: 'The latest render and the reference, as measured' });
  const statusAssist = el('span', { class: 'sb-item clickable', title: 'Chat' });
  statusAssist.addEventListener('click', () => {
    if (!store.info?.providers.some((p) => p.available)) return openSettings();
    wb.center.activate(chat);
    chat.focus();
  });
  wb.statusbar.append(statusConn, statusRender, ribbons.chip, el('span', { class: 'grow' }), statusMaster, statusRecord, statusAssist);
  const drawStatus = () => {
    statusConn.textContent = api.connected ? '● kernel' : '○ reconnecting…';
    statusConn.className = `sb-item ${api.connected ? '' : 'warn'}`;
    statusRecord.textContent = `record ${store.record}`;
    const r = store.latest();
    const m = r?.bounces.find((b) => b.kind === 'master')?.measurements ?? [];
    const v = (ms: typeof m, c: string) => ms.find((x) => x.channel === c)?.value;
    const parts: string[] = [];
    const i = v(m, 'loudness.integrated');
    if (r && i !== undefined) parts.push(`${r.revision} ${i.toFixed(1)} LUFS · ${v(m, 'loudness.true_peak')?.toFixed(1)} dBTP`);
    const ri = v(store.referenceMeasurements, 'loudness.integrated');
    if (ri !== undefined) parts.push(`reference ${ri.toFixed(1)} LUFS · ${v(store.referenceMeasurements, 'loudness.true_peak')?.toFixed(1)} dBTP`);
    statusMaster.textContent = parts.join('   │   ');
    const prov = store.info?.providers.filter((p) => p.available).map((p) => p.label) ?? [];
    statusAssist.textContent = prov.length ? `✦ ${prov.join(' · ')}` : '✦ no assistant keys';
  };
  (['renders', 'record', 'info', 'reference'] as const).forEach((t) => store.on(t, drawStatus));

  // ── live events ──────────────────────────────────────────────────────
  api.onMessage((msg) => {
    if (msg.type === 'delta') {
      store.record += (msg.deltas as { kind: string }[]).filter((d) => d.kind === 'value_emitted').length;
      store.emit('record');
      return;
    }
    if (msg.type === 'hello') {
      store.record = Number(msg.record) || 0;
      store.emit('record');
      return;
    }
    if (msg.type !== 'app') return;
    const ev = msg.event as { kind: string; [k: string]: unknown };
    switch (ev.kind) {
      case 'render':
        if (ev.state === 'started' || ev.state === 'progress') {
          store.progress = { revision: String(ev.revision), fraction: Number(ev.fraction ?? 0) };
          store.emit('render-progress');
          watchRender();
        } else if (ev.state === 'done') {
          renderDone(String(ev.revision), ev.report as { elapsed_ms: number; margins: { state: string }[] });
        } else {
          store.progress = null;
          store.emit('render-progress');
          store.say(`render ${ev.revision} failed: ${ev.error}`, 'error');
        }
        break;
      case 'session':
        void store.loadSession();
        // what fills a slot is read off the session
        void store.loadProfile();
        store.loadLinks();
        break;
      case 'profile':
        void store.loadProfile();
        store.loadLinks();
        break;
      case 'edits':
        store.loadLinks();
        break;
      case 'arrange':
        arrange.arrangeEvent(ev as unknown as { state: string; fraction?: number; what?: string; error?: string });
        if (ev.state === 'done') {
          const sum = ev.summary as { song_bars: number; clips: number; repeats: unknown[]; sections: unknown[]; seconds: number };
          store.say(`arranged: ${sum.clips} clips, ${sum.sections.length} sections, ${sum.repeats.length} repeats past the stems (${sum.seconds.toFixed(1)} s)`);
          void store.loadArrangement();
        }
        break;
      case 'tags':
        store.tagsBuilding = ev.state === 'building';
        if (ev.state === 'built') {
          const st = ev.stats as { entities: number; value: number; record: number };
          store.say(`tags: ${st.entities} parts, ${Math.round(st.value * 100)}% of pairs told apart, record ${st.record}${ev.note ? ` (${ev.note})` : ''}`);
          void store.loadTags();
        }
        break;
      case 'project':
        void store.loadAll();
        break;
      case 'file':
        void store.loadTree();
        if (ev.path === 'track.profile') void store.loadProfile();
        store.loadLinks();
        break;
      case 'set':
        store.setActivity = null;
        store.emit('set');
        break;
      case 'live':
        store.emit('live');
        break;
      case 'set-progress':
        store.setActivity = String(ev.message ?? '');
        store.emit('set');
        break;
      case 'distinctions':
        store.say(`${ev.model} draws on ${ev.revision}: ${(ev.distinctions as string[]).join(', ')}`);
        break;
    }
  });
  api.connect((up) => {
    drawStatus();
    // back after a gap: a render may have started or ended while away
    if (up) void checkRender().then((running) => running && watchRender());
  });
  drawStatus();

  // ── keyboard ─────────────────────────────────────────────────────────
  window.addEventListener('keydown', (e) => {
    const typing = (e.target as HTMLElement).closest('input, textarea, select, .monaco-editor');
    if (e.key === 'F5') {
      e.preventDefault();
      void doRender();
    } else if (e.key === ' ' && !typing) {
      e.preventDefault();
      if (looper.playing) looper.stop();
      else if (plans.playing) plans.stop();
      else player.toggle();
    } else if (e.key.toLowerCase() === 'l' && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      toggleLoop();
    } else if (e.key.toLowerCase() === 'd' && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      openShape();
    } else if (e.key.toLowerCase() === 'a' && !typing && !e.ctrlKey && !e.metaKey && !e.altKey) {
      player.ab();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'j') {
      e.preventDefault();
      wb.togglePanel();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
      e.preventDefault();
      wb.showView(document.querySelector('.wb.no-side') ? 'explorer' : null);
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'l') {
      e.preventDefault();
      wb.center.activate(chat);
      chat.focus();
    }
  });

  store.say(`studio ${store.info?.version} · project ${store.info?.project ?? '(none)'} · home ${store.info?.home}`);
  chat.focus();
}

void main();
