// The exported columns contain only plain numbers, codes and team names without commas.
(async () => {
    const mount = document.getElementById('medal-comparison');
    if (!mount) return;
    const url = new URL('data/comparison.csv', document.currentScript.src);
    const records = new Map();
    try {
        const response = await fetch(url);
        if (!response.ok) throw new Error(response.statusText);
        const [header, ...lines] = (await response.text()).trim().split(/\r?\n/);
        const keys = header.split(',');
        for (const line of lines) {
            const cells = line.split(',');
            if (cells.length !== keys.length) throw new Error('Unexpected row');
            const row = Object.fromEntries(keys.map((name, i) => [name, cells[i]]));
            if (!records.has(row.year)) records.set(row.year, new Map());
            records.get(row.year).set(row.NOC, row);
        }
        if (!records.get('2024')?.has('USA')) throw new Error('Missing default team');
    } catch {
        mount.textContent = '交互图暂时无法加载，可在下方下载逐队对照表。';
        return;
    }

    const root = mount.attachShadow({mode: 'open'});
    root.innerHTML = `
        <style>
            * { box-sizing: border-box; }
            section {
                background: var(--card-background);
                border: 1px solid var(--card-separator-color);
                border-radius: 14px;
                padding: clamp(14px, 3vw, 24px);
                color: var(--card-text-color-main);
                line-height: 1.55;
                font-size: 14px;
                font-variant-numeric: tabular-nums;
                container-type: inline-size;
            }
            header, .meta { display: flex; align-items: center; flex-wrap: wrap; gap: 6px 14px; justify-content: space-between; }
            header strong { font-size: 18px; }
            small, label, .head, .note { font-size: 13px; color: var(--card-text-color-secondary); }
            .filters { display: grid; grid-template-columns: 1fr 1.8fr .75fr; gap: 10px; margin: 18px 0 20px; }
            label { min-width: 0; }
            select {
                display: block;
                font: inherit;
                font-size: 14px;
                width: 100%;
                height: 40px;
                margin-top: 5px;
                padding: 0 5px;
                color: var(--card-text-color-main);
                border: 1px solid var(--card-text-color-tertiary);
                background: var(--card-background);
                border-radius: 7px;
                cursor: pointer;
            }
            select:focus-visible { outline: 2px solid var(--accent-color); outline-offset: 2px; }
            .meta { margin-bottom: 10px; }
            .meta strong { color: var(--accent-color-darker); }
            .line { display: grid; grid-template-columns: 65px minmax(0,1fr) 62px 85px; gap: 8px; min-height: 40px; align-items: center; }
            .line span:nth-last-child(-n+2) { text-align: right; }
            .head { min-height: 30px; border-bottom: 1px solid var(--card-separator-color); }
            .track { position: relative; height: 10px; border-radius: 2px; background: var(--surface-tint); }
            .fill { display: block; height: 100%; border-radius: 2px; background: var(--card-text-color-tertiary); }
            .core { color: var(--accent-color-darker); font-weight: 700; }
            .core .fill { background: var(--accent-color); }
            .mark { position: absolute; top: -4px; bottom: -4px; border-left: 2px solid var(--card-text-color-main); }
            .note { margin: 12px 0 0; background: var(--surface-tint); padding: 12px; border-radius: 8px; }
            @container (max-width: 410px) {
                .filters { grid-template-columns: 1.4fr 1fr; }
                label:nth-child(2) { grid-row: 2; grid-column: 1 / -1; }
                .line { font-size: 13px; grid-template-columns: 55px minmax(0,1fr) 47px 65px; gap: 5px; }
                .head { font-size: 12px; }
                .track { height: 8px; }
            }
        </style>
        <section aria-label="奥运奖牌预测交互对照">
            <header><strong>逐队预测对照</strong><small>奖牌数 · 枚</small></header>
            <div class="filters">
                <label>届次<select id="year"></select></label>
                <label>代表队<select id="team"></select></label>
                <label>指标<select id="target">
                    <option value="total">总牌</option><option value="gold">金牌</option>
                </select></label>
            </div>
            <div aria-live="polite" aria-atomic="true">
                <div class="meta"><strong id="actual"></strong><small id="key"></small></div>
                <div id="chart">
                    <div class="line head"><span>方案</span><span></span><span>预测</span><span id="measure"></span></div>
                    <div id="bars"></div>
                </div>
                <p id="note" class="note"></p>
            </div>
        </section>`;
    const el = id => root.getElementById(id);
    const year = el('year'), team = el('team'), target = el('target');
    const cities = {2008:'北京', 2012:'伦敦', 2016:'里约', 2020:'东京', 2024:'巴黎', 2028:'洛杉矶'};
    const featured = {USA:'美国', CHN:'中国', FRA:'法国', HKG:'中国香港', GBR:'英国', BRA:'巴西',
        NED:'荷兰', AUS:'澳大利亚', JPN:'日本', GER:'德国', KOR:'韩国', ITA:'意大利', CAN:'加拿大'};
    for (const y of records.keys()) year.add(new Option(y + ' ' + cities[y], y));
    year.value = '2024';
    // Keep the chosen team when changing years, including editions outside its candidate pool.
    const teams = new Map([...records.values()].flatMap(group => [...group]));
    for (const code of new Set([...Object.keys(featured), ...[...teams.keys()].sort()])) {
        const name = featured[code] || teams.get(code).team;
        team.add(new Option(code + ' · ' + name, code));
    }
    const fmt = n => n.toFixed(2);

    function render() {
        const row = records.get(year.value).get(team.value);
        el('chart').hidden = !row;
        if (!row) {
            el('actual').textContent = '本届候选池无此队';
            el('key').textContent = '';
            el('note').textContent = '这届没有该代码的预测记录。请换一个届次或代表队。';
            return;
        }
        const t = target.value;
        const future = row[t] === '';
        const actual = Number(row[t]);
        const models = [
            ['沿用上届', t + '_l1'], ['V1', 'v1_' + t], ['V2-Full', 'full_' + t], ['V2-Core', 'core_' + t]
        ];
        const maximum = Math.max(1, actual, ...models.map(([,key]) => Number(row[key])));
        const position = value => (100 * value / maximum) + '%';
        el('actual').textContent = future ? '2028 年情景外推' : '实际获得 ' + actual + ' 枚';
        el('key').textContent = future ? '尚无实绩' : '竖线标记实际值';
        el('measure').textContent = future ? '90% 区间' : '绝对误差';
        el('bars').replaceChildren();
        for (const [name, key] of models) {
            const val = Number(row[key]);
            const line = document.createElement('div');
            line.className = name === 'V2-Core' ? 'line core' : 'line';
            const label = document.createElement('span');
            label.textContent = name;
            const track = document.createElement('div');
            track.className = 'track';
            track.setAttribute('aria-hidden','true');
            const fill = document.createElement('i');
            fill.className = 'fill';
            fill.style.width = position(val);
            track.append(fill);
            if (!future) {
                const mark = document.createElement('i');
                mark.className = 'mark';
                mark.style.left = position(actual);
                track.append(mark);
            }
            const value = document.createElement('span'), score = document.createElement('span');
            value.textContent = fmt(val);
            score.textContent = future
                ? (row[key + '_lo'] ? row[key + '_lo'] + '–' + row[key + '_hi'] : '—')
                : fmt(Math.abs(actual - val));
            line.append(label, track, value, score);
            el('bars').append(line);
        }
        const diff = Math.abs(actual - Number(row['v1_' + t])) - Math.abs(actual - Number(row['core_' + t]));
        el('note').textContent = future ? '区间按整枚奖牌校准。横线表示点预测，破折号表示未列出区间。'
            : Math.abs(diff) < 0.005 ? 'V2-Core 与 V1 的绝对误差之差不足 0.005 枚。'
            : '相较 V1，V2-Core 的绝对误差' + (diff > 0 ? '减少 ' : '增加 ') + fmt(Math.abs(diff)) + ' 枚。';
    }
    for (const control of [year, team, target]) control.addEventListener('change', render);
    render();
})();
