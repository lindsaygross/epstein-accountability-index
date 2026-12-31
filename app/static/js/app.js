/* The Impunity Index — front end.
   Reads the static JSON written by scripts/build_site.py. No server calls. */

(function () {
    'use strict';

    const TIER = {
        0: { label: 'No consequence', short: 'None', cls: 't0', mod: '× 1.3' },
        1: { label: 'Soft consequence', short: 'Soft', cls: 't1', mod: '× 1.0' },
        2: { label: 'Hard consequence', short: 'Hard', cls: 't2', mod: '× 0.7' },
    };
    const PAGE = 40;

    const S = {
        meta: {}, people: [], bySlug: new Map(), byName: new Map(),
        charts: null, timeline: null,
        list: 'scored', q: '', tier: 'all', sector: '', country: '', flights: false, bb: false,
        sort: 'imp', dir: -1, shown: PAGE,
        tlFilter: 'all', tlShown: 12,
        lastFocus: null,
    };

    const $ = (sel, root) => (root || document).querySelector(sel);
    const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
    const esc = (v) => String(v == null ? '' : v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const num = (n) => Number(n || 0).toLocaleString('en-US');
    const fold = (s) => String(s || '').normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
    const safeUrl = (u) => (/^https?:\/\//i.test(u || '') ? u : '');

    function fmtDate(iso, long) {
        if (!iso) return '';
        const parts = String(iso).split('-').map(Number);
        const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
        const full = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
        const m = (long ? full : months)[(parts[1] || 1) - 1];
        if (parts.length === 1) return String(parts[0]);
        if (parts.length === 2 || !parts[2]) return `${m} ${parts[0]}`;
        return `${parts[2]} ${m} ${parts[0]}`;
    }

    /* ── Boot ─────────────────────────────────────────────── */

    document.addEventListener('DOMContentLoaded', () => {
        setupTheme();
        setupNotice();
        Promise.all([
            fetch('data/index.json').then((r) => r.json()),
            fetch('data/charts.json').then((r) => r.json()).catch(() => null),
            fetch('data/timeline.json').then((r) => r.json()).catch(() => null),
        ]).then(([index, charts, timeline]) => {
            S.meta = index.meta;
            S.people = index.people;
            S.people.forEach((p) => { S.bySlug.set(p.slug, p); S.byName.set(fold(p.name), p); p._k = fold(p.name); });
            S.charts = charts;
            S.timeline = timeline;

            fillNumbers();
            renderUnits();
            setupControls();
            renderIndex();
            renderBars();
            renderTimeline();
            renderModels();
            lazy('#strip-chart', renderStrip);
            lazy('#network-chart', renderNetwork);
            lazy('#semantic-chart', renderSemantic);
            setupDrawer();
            setupNavSpy();
            route();
        }).catch((err) => {
            console.error(err);
            $('#index-body').innerHTML = '<tr><td colspan="6">The data could not be loaded. Reload the page to try again.</td></tr>';
        });
    });

    function lazy(sel, fn) {
        const el = $(sel);
        if (!el) return;
        if (!('IntersectionObserver' in window)) { fn(); return; }
        const io = new IntersectionObserver((entries) => {
            if (entries.some((e) => e.isIntersecting)) { io.disconnect(); fn(); }
        }, { rootMargin: '300px' });
        io.observe(el);
    }

    /* ── Theme and notice ─────────────────────────────────── */

    function setupTheme() {
        $('#theme-toggle').addEventListener('click', () => {
            const root = document.documentElement;
            const dark = root.dataset.theme
                ? root.dataset.theme === 'dark'
                : window.matchMedia('(prefers-color-scheme: dark)').matches;
            root.dataset.theme = dark ? 'light' : 'dark';
            try { localStorage.setItem('impunity-theme', root.dataset.theme); } catch (e) { /* private mode */ }
        });
    }

    function setupNotice() {
        const box = $('#notice');
        let seen = false;
        try { seen = localStorage.getItem('impunity-notice') === '1'; } catch (e) { /* private mode */ }
        if (seen) return;
        box.hidden = false;
        document.body.classList.add('locked');
        $('#notice-ok').focus();
        $('#notice-ok').addEventListener('click', () => {
            box.hidden = true;
            document.body.classList.remove('locked');
            try { localStorage.setItem('impunity-notice', '1'); } catch (e) { /* private mode */ }
        });
    }

    /* ── Headline numbers ─────────────────────────────────── */

    function fillNumbers() {
        const m = S.meta;
        const any = m.tier1 + m.tier2;
        const values = {
            scored: num(m.scored),
            context: num(m.context),
            any: num(any),
            documents: num(m.documents),
            tier2: num(m.tier2),
            pct0: m.scored ? `${Math.round((m.tier0 / m.scored) * 100)}%` : '—',
        };
        $$('[data-n]').forEach((el) => { if (values[el.dataset.n] != null) el.textContent = values[el.dataset.n]; });

        const stamp = m.reviewed ? `Consequences checked ${fmtDate(m.reviewed)}` : `Built ${fmtDate(m.built)}`;
        $('#hero-stamp').textContent = `Epstein files · ${stamp}`;
        $('#footer-stamp').textContent = `${stamp}. Scores come from documents released through the DOJ's Epstein Files Transparency Act library.`;
    }

    /* ── Hero unit chart ──────────────────────────────────── */

    function scored() { return S.people.filter((p) => p.status === 'scored'); }

    function renderUnits() {
        const grid = $('#unit-grid');
        const readout = $('#unit-readout');
        const people = scored().slice().sort((a, b) => b.ev - a.ev);
        const frag = document.createDocumentFragment();
        people.forEach((p, i) => {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = `unit ${TIER[p.tier].cls}`;
            b.style.animationDelay = `${Math.min(i * 3, 1200)}ms`;
            b.dataset.slug = p.slug;
            b.setAttribute('aria-label', `${p.name}: ${TIER[p.tier].label.toLowerCase()}`);
            frag.appendChild(b);
        });
        grid.appendChild(frag);

        const show = (slug) => {
            const p = S.bySlug.get(slug);
            if (p) readout.innerHTML = `<b>${esc(p.name)}</b> · evidence ${p.ev.toFixed(1)} · ${TIER[p.tier].label.toLowerCase()}`;
        };
        grid.addEventListener('mouseover', (e) => { if (e.target.dataset.slug) show(e.target.dataset.slug); });
        grid.addEventListener('focusin', (e) => { if (e.target.dataset.slug) show(e.target.dataset.slug); });
        grid.addEventListener('click', (e) => { if (e.target.dataset.slug) openPerson(e.target.dataset.slug); });

        const m = S.meta;
        $('#unit-legend').innerHTML = [0, 1, 2].map((t) =>
            `<li><i class="sw ${TIER[t].cls}"></i>${TIER[t].label} <b>${num(m['tier' + t])}</b></li>`).join('');
    }

    /* ── Index ────────────────────────────────────────────── */

    function setupControls() {
        const sectors = [...new Set(scored().map((p) => p.sector).filter(Boolean))].sort();
        $('#sector-filter').insertAdjacentHTML('beforeend', sectors.map((s) => `<option value="${esc(s)}">${esc(cap(s))}</option>`).join(''));
        const counts = {};
        scored().forEach((p) => { if (p.country) counts[p.country] = (counts[p.country] || 0) + 1; });
        const countries = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
        $('#country-filter').insertAdjacentHTML('beforeend', countries.map((c) => `<option value="${esc(c)}">${esc(c)} (${counts[c]})</option>`).join(''));

        let t;
        $('#q').addEventListener('input', (e) => {
            clearTimeout(t);
            t = setTimeout(() => { S.q = fold(e.target.value.trim()); S.shown = PAGE; renderIndex(); }, 90);
        });
        $('#tier-filter').addEventListener('click', (e) => {
            const b = e.target.closest('button'); if (!b) return;
            S.tier = b.dataset.tier; S.shown = PAGE;
            $$('#tier-filter button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
            renderIndex();
        });
        $('#sector-filter').addEventListener('change', (e) => { S.sector = e.target.value; S.shown = PAGE; renderIndex(); });
        $('#country-filter').addEventListener('change', (e) => { S.country = e.target.value; S.shown = PAGE; renderIndex(); });
        $('#flights-filter').addEventListener('change', (e) => { S.flights = e.target.checked; S.shown = PAGE; renderIndex(); });
        $('#bb-filter').addEventListener('change', (e) => { S.bb = e.target.checked; S.shown = PAGE; renderIndex(); });

        $$('.tabs [role="tab"]').forEach((tab) => tab.addEventListener('click', () => {
            S.list = tab.dataset.list; S.shown = PAGE;
            if (S.list === 'context' && S.sort === 'imp') { S.sort = 'ev'; S.dir = -1; }
            if (S.list === 'scored' && S.sort === 'ev') { S.sort = 'imp'; S.dir = -1; }
            $$('.tabs [role="tab"]').forEach((x) => x.setAttribute('aria-selected', String(x === tab)));
            $('#context-note').hidden = S.list !== 'context';
            renderIndex();
        }));

        $$('#index-table thead button').forEach((b) => b.addEventListener('click', () => {
            const key = b.dataset.sort;
            if (S.sort === key) S.dir *= -1;
            else { S.sort = key; S.dir = (key === 'name' || key === 'sector') ? 1 : -1; }
            renderIndex();
        }));

        $('#show-more').addEventListener('click', () => { S.shown += PAGE * 2; renderIndex(); });
        $('#reset-filters').addEventListener('click', resetFilters);

        const body = $('#index-body');
        body.addEventListener('click', (e) => { const tr = e.target.closest('tr[data-slug]'); if (tr) openPerson(tr.dataset.slug); });
        body.addEventListener('keydown', (e) => {
            if (e.key !== 'Enter' && e.key !== ' ') return;
            const tr = e.target.closest('tr[data-slug]'); if (!tr) return;
            e.preventDefault(); openPerson(tr.dataset.slug);
        });

        const focusSearch = () => { $('#index').scrollIntoView(); $('#q').focus({ preventScroll: true }); };
        $('#open-search').addEventListener('click', focusSearch);
        document.addEventListener('keydown', (e) => {
            if (e.key !== '/' || e.metaKey || e.ctrlKey) return;
            if (/^(input|select|textarea)$/i.test(document.activeElement.tagName)) return;
            if (!$('#drawer').hidden || !$('#notice').hidden) return;
            e.preventDefault(); focusSearch();
        });
    }

    function resetFilters() {
        Object.assign(S, { q: '', tier: 'all', sector: '', country: '', flights: false, bb: false, shown: PAGE });
        $('#q').value = ''; $('#sector-filter').value = ''; $('#country-filter').value = '';
        $('#flights-filter').checked = false; $('#bb-filter').checked = false;
        $$('#tier-filter button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.tier === 'all')));
        renderIndex();
    }

    function cap(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : ''; }

    function filtered() {
        const rows = S.people.filter((p) => {
            if (p.status !== S.list) return false;
            if (S.q && !p._k.includes(S.q)) return false;
            if (S.list === 'scored' && S.tier !== 'all' && p.tier !== Number(S.tier)) return false;
            if (S.sector && p.sector !== S.sector) return false;
            if (S.country && p.country !== S.country) return false;
            if (S.flights && !(p.flights > 0)) return false;
            if (S.bb && !p.bb) return false;
            return true;
        });
        const k = S.sort, d = S.dir;
        rows.sort((a, b) => {
            let x = a[k], y = b[k];
            if (k === 'name' || k === 'sector') return d * String(x).localeCompare(String(y)) || a.name.localeCompare(b.name);
            x = x == null ? -1 : x; y = y == null ? -1 : y;
            return d * (x - y) || (b.ev - a.ev) || a.name.localeCompare(b.name);
        });
        return rows;
    }

    function renderIndex() {
        const rows = filtered();
        const page = rows.slice(0, S.shown);
        const isScored = S.list === 'scored';

        $('#index-body').innerHTML = page.map((p, i) => {
            const t = TIER[p.tier];
            const tierCell = isScored
                ? `<span class="chip ${t.cls}"><i class="sw ${t.cls}"></i>${t.label}</span>`
                : `<span class="chip role">${esc(p.role)}</span>`;
            const impCell = isScored
                ? `<span class="score${p.imp >= 7.5 ? ' crit' : ''}">${p.imp.toFixed(1)}</span>`
                : '<span class="score none">Not scored</span>';
            return `<tr data-slug="${esc(p.slug)}" tabindex="0">
                <td class="c-rank">${i + 1}</td>
                <td class="c-name"><span class="who">${avatar(p)}<span class="who-t"><span class="p-name">${esc(p.name)}</span>${p.bio ? `<span class="p-bio">${esc(p.bio)}</span>` : ''}</span></span></td>
                <td class="c-sector">${esc(p.sector)}</td>
                <td class="c-ev"><span class="meter"><i style="--w:${p.ev * 10}%"></i>${p.ev.toFixed(1)}</span></td>
                <td class="c-tier">${tierCell}</td>
                <td class="c-imp">${impCell}</td>
            </tr>`;
        }).join('');

        $('#index-empty').hidden = rows.length > 0;
        $('#index-table').hidden = rows.length === 0;
        $('#show-more').hidden = rows.length <= S.shown;
        $('#show-more').textContent = `Show more (${num(rows.length - page.length)} left)`;
        $('#result-count').textContent = `${num(rows.length)} ${rows.length === 1 ? 'person' : 'people'}`;

        $$('#index-table thead button').forEach((b) => {
            if (b.dataset.sort === S.sort) b.setAttribute('aria-sort', S.dir === 1 ? 'ascending' : 'descending');
            else b.removeAttribute('aria-sort');
        });
        $$('#tier-filter button').forEach((b) => { b.disabled = !isScored; });
    }

    /* ── Sector and country bars ──────────────────────────── */

    function renderBars() {
        const people = scored();
        const by = (key) => {
            const g = {};
            people.forEach((p) => {
                const k = p[key]; if (!k) return;
                g[k] = g[k] || { n: 0, any: 0 };
                g[k].n += 1; if (p.tier > 0) g[k].any += 1;
            });
            return g;
        };

        const sec = by('sector');
        const secRows = Object.keys(sec).filter((k) => sec[k].n >= 5)
            .sort((a, b) => sec[b].any / sec[b].n - sec[a].any / sec[a].n);
        const maxShare = Math.max(0.01, ...secRows.map((k) => sec[k].any / sec[k].n));
        $('#sector-bars').innerHTML = secRows.map((k) => {
            const share = sec[k].any / sec[k].n;
            return `<button type="button" class="bar-row" data-sector="${esc(k)}" title="Filter the index to ${esc(k)}">
                <span class="lbl">${esc(k)}</span>
                <span class="trk"><i class="t1" style="--w:${(share / maxShare) * 100}%"></i></span>
                <span class="val">${sec[k].any} of ${sec[k].n}</span></button>`;
        }).join('');
        $('#sector-bars').addEventListener('click', (e) => {
            const b = e.target.closest('[data-sector]'); if (!b) return;
            resetFilters(); S.sector = b.dataset.sector; $('#sector-filter').value = S.sector;
            renderIndex(); $('#index').scrollIntoView();
        });

        const cty = by('country');
        const ctyRows = Object.keys(cty).sort((a, b) => cty[b].n - cty[a].n).slice(0, 9);
        const maxN = Math.max(1, ...ctyRows.map((k) => cty[k].n));
        $('#country-bars').innerHTML = ctyRows.map((k) =>
            `<button type="button" class="bar-row" data-country="${esc(k)}" title="Filter the index to ${esc(k)}">
                <span class="lbl">${esc(k)}</span>
                <span class="trk"><i style="--w:${(cty[k].n / maxN) * 100}%"></i></span>
                <span class="val">${num(cty[k].n)}</span></button>`).join('');
        $('#country-bars').addEventListener('click', (e) => {
            const b = e.target.closest('[data-country]'); if (!b) return;
            resetFilters(); S.country = b.dataset.country; $('#country-filter').value = S.country;
            renderIndex(); $('#index').scrollIntoView();
        });
    }

    /* ── Strip chart: evidence by consequence ─────────────── */

    function renderStrip() {
        const el = $('#strip-chart');
        if (!window.d3 || !el) return;
        const people = scored();
        const W = Math.max(320, el.clientWidth);
        const narrow = W < 560;
        const rowH = narrow ? 118 : 104;
        const m = { t: 8, r: 14, b: 38, l: narrow ? 8 : 150 };
        const H = m.t + rowH * 3 + m.b;
        const x = d3.scaleLinear().domain([0, 10]).range([m.l, W - m.r]);
        const r = narrow ? 3.4 : 4.4;

        const svg = d3.select(el).html('').append('svg').attr('viewBox', `0 0 ${W} ${H}`);
        const axis = svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${H - m.b})`)
            .call(d3.axisBottom(x).ticks(narrow ? 5 : 10).tickSize(-(rowH * 3)).tickPadding(10));
        axis.select('.domain').remove();
        svg.append('text').attr('x', W - m.r).attr('y', H - 4).attr('text-anchor', 'end').text('Evidence index (0–10) →');

        [0, 1, 2].forEach((tier, i) => {
            const y0 = m.t + i * rowH;
            const rows = people.filter((p) => p.tier === tier);
            svg.append('line').attr('x1', 0).attr('x2', W).attr('y1', y0).attr('y2', y0).attr('stroke', 'var(--rule)');
            svg.append('text').attr('class', 'row-label').attr('x', narrow ? m.l : 0).attr('y', y0 + 18).text(TIER[tier].label);
            svg.append('text').attr('x', narrow ? m.l : 0).attr('y', y0 + 34).text(`${rows.length} ${rows.length === 1 ? 'person' : 'people'}`);

            // Dodge dots vertically so none overlap (simple beeswarm).
            const placed = [];
            const cy = y0 + rowH / 2 + (narrow ? 12 : 0);
            const half = rowH / 2 - r - (narrow ? 14 : 4);
            rows.slice().sort((a, b) => a.ev - b.ev).forEach((p) => {
                const px = x(p.ev);
                let off = 0, step = 0;
                const clash = (o) => placed.some((q) => Math.abs(q.x - px) < r * 2 && Math.abs(q.o - o) < r * 2);
                while (clash(off) && Math.abs(off) < half) { step += 1; off = (step % 2 ? 1 : -1) * Math.ceil(step / 2) * (r * 2 + 0.5); }
                placed.push({ x: px, o: off, p });
            });
            svg.append('g').selectAll('circle').data(placed).join('circle')
                .attr('class', `dot ${TIER[tier].cls}`).attr('r', r)
                .attr('cx', (d) => d.x).attr('cy', (d) => cy + Math.max(-half, Math.min(half, d.o)))
                .attr('tabindex', -1)
                .on('mouseenter', (e, d) => { $('#strip-readout').innerHTML = `<b>${esc(d.p.name)}</b> · evidence ${d.p.ev.toFixed(1)} · ${TIER[tier].label.toLowerCase()}`; })
                .on('click', (e, d) => openPerson(d.p.slug));
        });
        redrawOnResize(el, renderStrip);
    }

    /* ── Network ──────────────────────────────────────────── */

    function renderNetwork() {
        const el = $('#network-chart');
        if (!window.d3 || !el || !S.charts) return;
        const W = Math.max(320, el.clientWidth);
        const H = W < 700 ? 440 : 600;
        const nodes = S.charts.network.nodes.map((slug) => ({ ...S.bySlug.get(slug) })).filter((n) => n.slug);
        const ids = new Set(nodes.map((n) => n.slug));
        const links = S.charts.network.edges.filter((e) => ids.has(e.s) && ids.has(e.t)).map((e) => ({ source: e.s, target: e.t, w: e.w }));
        const rad = d3.scaleSqrt().domain([0, 10]).range([3, W < 700 ? 13 : 19]);
        const maxW = d3.max(links, (l) => l.w) || 1;

        const svg = d3.select(el).html('').append('svg').attr('viewBox', `0 0 ${W} ${H}`);
        const link = svg.append('g').selectAll('line').data(links).join('line')
            .attr('class', 'link').attr('stroke-width', (d) => 0.6 + (d.w / maxW) * 4);
        const node = svg.append('g').selectAll('circle').data(nodes).join('circle')
            .attr('class', (d) => `dot ${TIER[d.tier].cls}`).attr('r', (d) => rad(d.ev));
        const labelled = new Set(nodes.slice().sort((a, b) => b.ev - a.ev).slice(0, W < 700 ? 6 : 14).map((n) => n.slug));
        const label = svg.append('g').selectAll('text').data(nodes).join('text')
            .attr('class', 'node-label').attr('text-anchor', 'middle')
            .text((d) => d.name).style('display', (d) => (labelled.has(d.slug) ? null : 'none'));

        const sim = d3.forceSimulation(nodes)
            .force('link', d3.forceLink(links).id((d) => d.slug).distance(W < 700 ? 60 : 110).strength((l) => 0.03 + (l.w / maxW) * 0.3))
            .force('charge', d3.forceManyBody().strength(W < 700 ? -150 : -420))
            .force('center', d3.forceCenter(W / 2, H / 2))
            .force('x', d3.forceX(W / 2).strength(W < 700 ? 0.12 : 0.035)).force('y', d3.forceY(H / 2).strength(W < 700 ? 0.1 : 0.11))
            .force('collide', d3.forceCollide().radius((d) => rad(d.ev) + (W < 700 ? 5 : 9)))
            .stop();
        for (let i = 0; i < 260; i += 1) sim.tick();
        nodes.forEach((d) => {
            d.x = Math.max(rad(d.ev) + 2, Math.min(W - rad(d.ev) - 2, d.x));
            d.y = Math.max(rad(d.ev) + 12, Math.min(H - rad(d.ev) - 2, d.y));
        });
        link.attr('x1', (d) => d.source.x).attr('y1', (d) => d.source.y).attr('x2', (d) => d.target.x).attr('y2', (d) => d.target.y);
        node.attr('cx', (d) => d.x).attr('cy', (d) => d.y);
        label.attr('x', (d) => d.x).attr('y', (d) => d.y - rad(d.ev) - 5);

        const readout = $('#network-readout');
        const rest = readout.textContent;
        const focus = (d) => {
            const near = new Set([d.slug]);
            links.forEach((l) => { if (l.source.slug === d.slug) near.add(l.target.slug); if (l.target.slug === d.slug) near.add(l.source.slug); });
            node.classed('dim', (n) => !near.has(n.slug)).classed('hot', (n) => n.slug === d.slug);
            link.classed('hot', (l) => l.source.slug === d.slug || l.target.slug === d.slug)
                .classed('dim', (l) => !(l.source.slug === d.slug || l.target.slug === d.slug));
            label.style('display', (n) => (near.has(n.slug) ? null : 'none'));
            readout.innerHTML = `<b>${esc(d.name)}</b> · named alongside ${near.size - 1} others here · evidence ${d.ev.toFixed(1)}`;
        };
        const clear = () => {
            node.classed('dim', false).classed('hot', false);
            link.classed('hot', false).classed('dim', false);
            label.style('display', (n) => (labelled.has(n.slug) ? null : 'none'));
            readout.textContent = rest;
        };
        node.on('mouseenter', (e, d) => focus(d)).on('mouseleave', clear).on('click', (e, d) => openPerson(d.slug));
        redrawOnResize(el, renderNetwork);
    }

    /* ── Semantic map ─────────────────────────────────────── */

    function renderSemantic() {
        const el = $('#semantic-chart');
        if (!window.d3 || !el || !S.charts) return;
        const pts = S.charts.semantic.map((d) => ({ ...d, p: S.bySlug.get(d.slug) })).filter((d) => d.p && d.p.ev >= 1);
        const W = Math.max(280, el.clientWidth), H = Math.min(420, Math.max(300, W * 0.72));
        const pad = 12;
        const x = d3.scaleLinear().domain(d3.extent(pts, (d) => d.x)).range([pad, W - pad]);
        const y = d3.scaleLinear().domain(d3.extent(pts, (d) => d.y)).range([H - pad, pad]);
        const svg = d3.select(el).html('').append('svg').attr('viewBox', `0 0 ${W} ${H}`);
        pts.sort((a, b) => a.p.tier - b.p.tier);
        svg.selectAll('circle').data(pts).join('circle')
            .attr('class', (d) => `dot ${TIER[d.p.tier].cls}`)
            .attr('r', (d) => 2.2 + d.p.ev * 0.35).attr('cx', (d) => x(d.x)).attr('cy', (d) => y(d.y))
            .attr('fill-opacity', (d) => (d.p.tier ? 1 : 0.55))
            .on('mouseenter', (e, d) => { $('#semantic-readout').innerHTML = `<b>${esc(d.p.name)}</b> · ${esc(d.p.sector)} · ${TIER[d.p.tier].label.toLowerCase()}`; })
            .on('click', (e, d) => openPerson(d.p.slug));
        redrawOnResize(el, renderSemantic);
    }

    const resizeBound = new WeakSet();
    function redrawOnResize(el, fn) {
        if (resizeBound.has(el)) return;
        resizeBound.add(el);
        let w = el.clientWidth, t;
        window.addEventListener('resize', () => {
            clearTimeout(t);
            t = setTimeout(() => { if (Math.abs(el.clientWidth - w) > 24) { w = el.clientWidth; fn(); } }, 180);
        });
    }

    /* ── Timeline ─────────────────────────────────────────── */

    const TL_LABEL = {
        all: 'All', release: 'Releases', us_proceedings: 'U.S. proceedings',
        international: 'International', institutional: 'Resignations', survivors: 'Survivors',
    };

    function renderTimeline() {
        const tl = S.timeline;
        const items = (tl && tl.items) || [];
        const section = $('#timeline');
        if (!items.length) { section.hidden = true; $$('a[href="#timeline"]').forEach((a) => { a.hidden = true; }); return; }
        if (tl.as_of) $('#timeline-dek').textContent += ` Last checked ${fmtDate(tl.as_of)}.`;

        const cats = ['all', ...Object.keys(TL_LABEL).filter((c) => c !== 'all' && items.some((i) => i.category === c))];
        const bar = $('#timeline-filter');
        bar.innerHTML = cats.map((c) => `<button type="button" data-cat="${c}" aria-pressed="${c === S.tlFilter}">${TL_LABEL[c]}</button>`).join('');
        bar.addEventListener('click', (e) => {
            const b = e.target.closest('button'); if (!b) return;
            S.tlFilter = b.dataset.cat; S.tlShown = 12;
            $$('button', bar).forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
            drawTimeline();
        });
        $('#timeline-more').addEventListener('click', () => { S.tlShown += 100; drawTimeline(); });
        $('#timeline-list').addEventListener('click', (e) => { const b = e.target.closest('[data-slug]'); if (b) openPerson(b.dataset.slug); });
        drawTimeline();
    }

    function drawTimeline() {
        const all = S.timeline.items.slice().sort((a, b) => String(b.date).localeCompare(String(a.date)));
        const rows = all.filter((i) => S.tlFilter === 'all' || i.category === S.tlFilter);
        $('#timeline-list').innerHTML = rows.slice(0, S.tlShown).map((i) => {
            const people = (i.people || []).map((n) => S.byName.get(fold(n))).filter(Boolean);
            const links = (i.sources || []).filter((s) => safeUrl(s.url)).slice(0, 3)
                .map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.outlet || 'Source')} ↗</a>`).join('');
            return `<li>
                <div class="tl-date">${esc(fmtDate(i.date))}<em>${esc(TL_LABEL[i.category] || '')}</em></div>
                <div class="tl-body">
                    <h3>${esc(i.headline)}</h3>
                    ${i.detail ? `<p>${esc(i.detail)}</p>` : ''}
                    ${links ? `<div class="tl-links">${links}</div>` : ''}
                    ${people.length ? `<div class="tl-people">${people.map((p) => `<button type="button" class="pill" data-slug="${esc(p.slug)}">${esc(p.name)}</button>`).join('')}</div>` : ''}
                </div></li>`;
        }).join('');
        $('#timeline-more').hidden = rows.length <= S.tlShown;
    }

    /* ── Models ───────────────────────────────────────────── */

    function renderModels() {
        if (!S.charts) return;
        const m = S.charts.models || {};
        const rows = [
            ['majority_classifier', 'Majority baseline', 'Always answers "no consequence"'],
            ['logistic_baseline', 'Logistic regression', '7 tabular features, balanced classes'],
            ['random_forest_tfidf', 'Random forest + TF-IDF', 'Tabular features plus 500 bigrams'],
            ['sentence_transformer_svc', 'Sentence embeddings + SVC', 'MiniLM embeddings, frozen encoder'],
            ['legal_bert', 'Legal-BERT, fine-tuned', 'Negative result, kept on record'],
        ].filter((r) => m[r[0]]);
        const best = rows.slice().sort((a, b) => (m[b[0]].f1_macro || 0) - (m[a[0]].f1_macro || 0))[0];
        const pct = (v) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
        const dec = (v) => (v == null ? '—' : Number(v).toFixed(2));
        const cm = (c) => (!c || c.length !== 2 ? '—'
            : `<span class="cm" title="Rows: actual none, actual consequence. Columns: predicted none, predicted consequence."><span class="ok">${c[0][0]}</span><span>${c[0][1]}</span><span>${c[1][0]}</span><span class="ok">${c[1][1]}</span></span>`);
        $('#model-table').innerHTML = `<thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Precision</th><th>Recall</th><th>MCC</th><th>Confusion</th></tr></thead><tbody>${
            rows.map(([key, name, note]) => {
                const r = m[key];
                return `<tr class="${best && key === best[0] ? 'best' : ''}"><td>${name}${best && key === best[0] ? ' · best F1' : ''}<small>${note}</small></td>
                    <td>${pct(r.accuracy)}</td><td>${dec(r.f1_macro)}</td><td>${dec(r.precision_positive)}</td><td>${dec(r.recall_positive)}</td><td>${dec(r.mcc)}</td><td>${cm(r.confusion_matrix)}</td></tr>`;
            }).join('')}</tbody>`;

        const ab = (S.charts.ablation || []).slice(0, 9);
        const top = Math.max(0.01, ...ab.map((a) => a.f1_macro));
        $('#ablation-bars').innerHTML = ab.map((a, i) =>
            `<div class="bar-row"><span class="lbl" title="${esc(a.run)}">${esc(a.run.replace(/_/g, ' '))}</span>
                <span class="trk"><i class="${i === 0 ? 'ref' : ''}" style="--w:${(a.f1_macro / top) * 100}%"></i></span>
                <span class="val">${Number(a.f1_macro).toFixed(2)}</span></div>`).join('');
    }

    /* ── Profile drawer ───────────────────────────────────── */

    function setupDrawer() {
        $('#drawer-close').addEventListener('click', closePerson);
        $('#scrim').addEventListener('click', closePerson);
        document.addEventListener('keydown', (e) => {
            const drawer = $('#drawer');
            if (drawer.hidden) return;
            if (e.key === 'Escape') { closePerson(); return; }
            if (e.key !== 'Tab') return;
            const f = $$('a[href], button:not([disabled]), [tabindex="0"]', drawer).filter((x) => x.offsetParent !== null);
            if (!f.length) return;
            const first = f[0], last = f[f.length - 1];
            if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
            else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
        });
        $('#drawer-copy').addEventListener('click', (e) => {
            const btn = e.currentTarget;
            const done = () => { btn.textContent = 'Link copied'; setTimeout(() => { btn.textContent = 'Copy link'; }, 1600); };
            if (navigator.clipboard) navigator.clipboard.writeText(location.href).then(done, done); else done();
        });
        $('#drawer-body').addEventListener('click', (e) => { const b = e.target.closest('[data-slug]'); if (b) openPerson(b.dataset.slug); });
        window.addEventListener('hashchange', route);
    }

    function route() {
        const m = location.hash.match(/^#p\/(.+)$/);
        if (m && S.bySlug.has(decodeURIComponent(m[1]))) showPerson(decodeURIComponent(m[1]));
        else if (!$('#drawer').hidden) hideDrawer();
    }

    function openPerson(slug) {
        if (!S.bySlug.has(slug)) return;
        if ($('#drawer').hidden) S.lastFocus = document.activeElement;
        if (location.hash === `#p/${slug}`) showPerson(slug); else location.hash = `p/${slug}`;
    }

    function closePerson() {
        history.pushState('', document.title, location.pathname + location.search);
        hideDrawer();
    }

    function hideDrawer() {
        $('#drawer').hidden = true; $('#scrim').hidden = true;
        document.body.classList.remove('locked');
        if (S.lastFocus && S.lastFocus.focus) S.lastFocus.focus({ preventScroll: true });
    }

    // A verified portrait where one exists, initials otherwise.
    function initials(name) {
        const w = String(name).replace(/[^\p{L}\s'-]/gu, ' ').trim().split(/\s+/).filter((x) => !/^(jr|sr|ii|iii|iv)$/i.test(x));
        if (!w.length) return '?';
        return (w[0][0] + (w.length > 1 ? w[w.length - 1][0] : '')).toUpperCase();
    }
    function avatar(p, big) {
        const cls = big ? 'av av-lg' : 'av';
        const px = big ? 96 : 40;
        return p.ph
            ? `<span class="${cls}"><img src="static/portraits/${esc(p.ph)}" alt="" width="${px}" height="${px}" loading="lazy" decoding="async"></span>`
            : `<span class="${cls} av-none" aria-hidden="true">${esc(initials(p.name))}</span>`;
    }
    function photoCredit(ph) {
        if (!ph) return '';
        const by = ph.credit ? `${esc(ph.credit)}, ` : '';
        return `<p class="d-credit">Photo: ${by}${esc(ph.license)}, <a href="${esc(ph.source)}" target="_blank" rel="noopener">Wikimedia Commons</a></p>`;
    }

    function showPerson(slug) {
        const base = S.bySlug.get(slug);
        const drawer = $('#drawer'), body = $('#drawer-body');
        drawer.hidden = false; $('#scrim').hidden = false;
        document.body.classList.add('locked');
        drawer.setAttribute('aria-label', `Profile: ${base.name}`);
        $('#drawer-kicker').textContent = base.status === 'scored' ? 'Profile' : 'Listed for context';
        body.innerHTML = `<h2 class="d-name">${esc(base.name)}</h2><p class="d-loading">Loading documents and sources…</p>`;
        body.scrollTop = 0;
        drawer.focus({ preventScroll: true });

        fetch(`data/person/${encodeURIComponent(slug)}.json`).then((r) => r.json()).then((d) => {
            if (location.hash !== `#p/${slug}`) return;
            body.innerHTML = profileHtml(base, d);
        }).catch(() => {
            body.innerHTML = `<h2 class="d-name">${esc(base.name)}</h2><p class="d-loading">This profile could not be loaded.</p>`;
        });
    }

    function profileHtml(base, d) {
        const t = TIER[d.consequence_tier] || TIER[0];
        const isScored = d.status === 'scored';
        const meta = [
            base.sector ? `<span class="chip role">${esc(base.sector)}</span>` : '',
            d.nationality && d.nationality !== 'nan' ? `<span class="chip role">${esc(d.nationality)}</span>` : (base.country ? `<span class="chip role">${esc(base.country)}</span>` : ''),
            !isScored && d.role_label ? `<span class="chip role">${esc(d.role_label)}</span>` : '',
        ].join('');

        let html = `<div class="d-head">${avatar(base, true)}<h2 class="d-name">${esc(d.name)}</h2></div>
            ${d.bio ? `<p class="d-bio">${esc(d.bio)}</p>` : ''}
            <div class="d-meta">${meta}</div>${photoCredit(d.photo)}`;

        if (isScored) {
            const crit = d.impunity_index >= 7.5;
            html += `<div class="d-score">
                <div class="big${crit ? ' crit' : ''}">${d.impunity_index.toFixed(1)}<small>/ 10</small></div>
                <div>
                    <div class="lvl">Impunity index · ${esc(d.level)}</div>
                    <div class="d-eq">evidence <b>${d.evidence_index.toFixed(1)}</b> ${t.mod} <span>(${t.label.toLowerCase()})</span></div>
                    <div class="d-rule${crit ? ' crit' : ''}"><i style="--w:${d.impunity_index * 10}%"></i></div>
                </div>
                <p class="fine">A high score means a large documentary footprint and little consequence. It is not a finding of wrongdoing.</p>
            </div>`;
        } else {
            html += `<div class="d-context"><b>${esc(d.role_label || 'Listed for context')}.</b> ${esc(d.role_note || '')} People in this group appear in the files because of what they did about Epstein or what was done to them.</div>`;
        }

        if (isScored) {
            const sources = (d.sources || []).filter((s) => safeUrl(s.url));
            const fallback = !sources.length && safeUrl(d.source_url) ? `<a href="${esc(d.source_url)}" target="_blank" rel="noopener">Background ↗</a>` : '';
            html += `<section class="d-section d-cons"><h3>What happened</h3>
                <span class="chip ${t.cls}"><i class="sw ${t.cls}"></i>${t.label}</span>
                ${d.consequence_description ? `<p>${esc(d.consequence_description)}</p>` : '<p class="fine">No consequence connected to Epstein has been recorded for this person.</p>'}
                ${sources.length || fallback ? `<div class="d-sources">${sources.map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)} ↗<small>${esc([s.source || s.outlet, s.date].filter(Boolean).join(' · '))}</small></a>`).join('')}${fallback}</div>` : ''}
                ${S.meta.reviewed ? `<p class="fine">Status checked ${esc(fmtDate(S.meta.reviewed))}. <a href="about.html#corrections">Report an error</a></p>` : ''}
            </section>`;
        }

        const facts = [
            [num(d.jmail_doc_count), 'emails and EFTA documents'],
            [num(d.doc_mentions), 'mentions in the DOJ corpus'],
            [num(d.keyword_cooccurrence), 'appearances near case keywords'],
            [num(d.flights), 'flight-log legs'],
            [num((d.connections || []).length), 'people named alongside'],
            [d.in_black_book ? 'Yes' : 'No', "in Epstein's contact book"],
        ];
        html += `<section class="d-section"><h3>In the files</h3>
            <div class="d-facts">${facts.map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join('')}</div></section>`;

        const cites = (d.citations || []).slice(0, 6);
        if (cites.length) {
            html += `<section class="d-section"><h3>Documents</h3><div class="d-docs">${cites.map((c) => {
                const quote = String(c.quote || '').replace(/\s+/g, ' ').trim();
                const url = safeUrl(c.url);
                return `<article class="d-doc"><header><span>${esc(c.topic || c.source || 'Document')}</span>
                    ${c.efta_id ? (url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(c.efta_id)} ↗</a>` : `<span>${esc(c.efta_id)}</span>`) : ''}</header>
                    ${quote ? `<blockquote>“${esc(quote.length > 260 ? `${quote.slice(0, 260)}…` : quote)}”</blockquote>` : ''}</article>`;
            }).join('')}</div>
            <p class="fine" style="margin-top:.9rem">Excerpts are pulled automatically and may be partial. If a link does not open, search the EFTA number in the <a href="https://www.justice.gov/epstein" target="_blank" rel="noopener">DOJ library</a>.</p></section>`;
        }

        const conns = (d.connections || []).filter((c) => c.slug);
        if (conns.length) {
            html += `<section class="d-section"><h3>Named in the same documents</h3><div class="d-list">${
                conns.map((c) => `<button type="button" class="pill" data-slug="${esc(c.slug)}">${esc(c.name)}<small>${c.weight}</small></button>`).join('')}</div></section>`;
        }

        const preds = d.predictions || {};
        const order = [['logistic_regression', 'Logistic regression'], ['random_forest_tfidf', 'Random forest + TF-IDF'], ['sentence_transformer_svc', 'Embeddings + SVC'], ['consensus', 'Average']];
        const bars = order.filter(([k]) => preds[k] && preds[k].probability != null);
        if (isScored && bars.length) {
            html += `<section class="d-section"><h3>Model signal</h3><div class="d-models">${bars.map(([k, label]) => {
                const pr = preds[k].probability;
                return `<div class="bar-row"><span class="lbl">${label}</span><span class="trk"><i style="--w:${pr * 100}%"></i></span><span class="val">${(pr * 100).toFixed(0)}%</span></div>`;
            }).join('')}</div>
            <p class="fine" style="margin-top:.8rem">How strongly each model associates this person's document pattern with people who faced a consequence. The models are weak (see <a href="#models" id="to-models">Models</a>) and this is not a prediction about the person.</p></section>`;
        }
        return html;
    }

    /* ── Nav highlight ────────────────────────────────────── */

    function setupNavSpy() {
        if (!('IntersectionObserver' in window)) return;
        const links = new Map($$('.mast-nav a[href^="#"]').map((a) => [a.getAttribute('href').slice(1), a]));
        const io = new IntersectionObserver((entries) => {
            entries.forEach((e) => {
                if (!e.isIntersecting) return;
                links.forEach((a) => a.classList.remove('current'));
                const a = links.get(e.target.id); if (a) a.classList.add('current');
            });
        }, { rootMargin: '-45% 0px -50% 0px' });
        links.forEach((a, id) => { const sec = document.getElementById(id); if (sec) io.observe(sec); });
    }
})();
