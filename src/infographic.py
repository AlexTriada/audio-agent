"""
HTML-отчёт: инфографика + интерактивный транскрипт.

Отчёт полностью автономен: графики строятся matplotlib и встраиваются как
base64 PNG, JS и CSS инлайновые, внешние CDN не используются. Для проекта,
смысл которого — не выпускать данные из машины, подгрузка скриптов со
стороннего домена при открытии отчёта была бы противоречием.

Безопасность: текст транскрипта НИКОГДА не вставляется в innerHTML. Он
передаётся в страницу как JSON внутри <script type="application/json">
и рендерится через textContent. Это не паранойя: транскрипт — это
недоверенный ввод (что человек сказал, то модель и записала), а отчёты
пересылают коллегам. Строка вида <img src=x onerror=...> в речи или, куда
вероятнее, в имени файла, при склейке через innerHTML выполнилась бы как
разметка. Дополнительно экранируется последовательность "</" в JSON, иначе
"</script>" внутри данных закрыл бы тег раньше времени.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .merge import SpeakerStats, TranscriptSegment

_PALETTE = [
    "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2",
    "#EECA3B", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC",
]


def _colors(speakers: list[str]) -> dict[str, str]:
    return {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(speakers)}


def _png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _plot_timeline(segments: list[TranscriptSegment], colors: dict[str, str]) -> str:
    speakers = list(colors)
    fig, ax = plt.subplots(figsize=(11, max(1.6, 0.55 * len(speakers))))
    rows = {name: i for i, name in enumerate(speakers)}
    for seg in segments:
        ax.barh(rows[seg.speaker], seg.end - seg.start, left=seg.start,
                height=0.6, color=colors[seg.speaker])
    ax.set_yticks(list(rows.values()))
    ax.set_yticklabels(speakers)
    ax.set_xlabel("Время, с")
    ax.set_title("Кто когда говорил")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.invert_yaxis()
    return _png(fig)


def _plot_share(stats: list[SpeakerStats], colors: dict[str, str]) -> str:
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.pie(
        [s.total_time_s for s in stats],
        labels=[f"{s.speaker}\n{s.total_time_s:.0f} с" for s in stats],
        colors=[colors[s.speaker] for s in stats],
        autopct="%1.0f%%", startangle=90,
    )
    ax.set_title("Доля времени речи")
    return _png(fig)


def _plot_wpm(stats: list[SpeakerStats], colors: dict[str, str]) -> str:
    fig, ax = plt.subplots(figsize=(5.6, max(1.6, 0.55 * len(stats))))
    names = [s.speaker for s in stats]
    ax.barh(names, [s.words_per_minute for s in stats], color=[colors[n] for n in names])
    ax.set_xlabel("Слов в минуту")
    ax.set_title("Темп речи")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.invert_yaxis()
    return _png(fig)


_PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Транскрипт — {title}</title>
<style>
 :root {{ --line:#e3e8ef; --muted:#5a6675; }}
 body {{ font:16px/1.6 -apple-system,Segoe UI,Roboto,Arial,sans-serif; color:#18202b;
        max-width:1000px; margin:2rem auto; padding:0 1rem; }}
 h1 {{ font-size:1.5rem; margin-bottom:.3rem; }}
 h2 {{ font-size:1.15rem; margin:2.2rem 0 .6rem; border-bottom:1px solid var(--line); padding-bottom:.3rem; }}
 .meta {{ background:#f6f7f9; border:1px solid var(--line); border-radius:8px; padding:.9rem 1.1rem; }}
 .meta div {{ display:flex; gap:.6rem; padding:.15rem 0; }}
 .meta b {{ min-width:15rem; font-weight:600; color:var(--muted); }}
 .warn {{ background:#fff6e5; border-color:#f0d9a8; }}
 .charts {{ display:flex; flex-wrap:wrap; gap:1.2rem; align-items:flex-start; }}
 .charts img {{ max-width:100%; height:auto; }}
 .tools {{ display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; margin:.8rem 0; }}
 input[type=search] {{ padding:.5rem .7rem; border:1px solid #b9c3d1; border-radius:6px; min-width:16rem; }}
 button {{ padding:.4rem .7rem; border:1px solid #b9c3d1; background:#fff; border-radius:6px; cursor:pointer; }}
 button.on {{ background:#18202b; color:#fff; border-color:#18202b; }}
 audio {{ width:100%; margin:.5rem 0; }}
 #filters {{ display:flex; flex-wrap:wrap; gap:.5rem; }}
 .filter-group {{ display:inline-flex; gap:.2rem; }}
 .filter-group button.edit {{ padding:.4rem .5rem; }}
 .row {{ display:flex; gap:.7rem; padding:.5rem .4rem; border-bottom:1px solid #eef1f5; cursor:pointer; align-items:flex-start; }}
 .row:hover {{ background:#f7f9fc; }}
 .row.play {{ background:#eef4ff; }}
 .row.noted {{ background:#fffaf0; }}
 .ts {{ color:var(--muted); font-variant-numeric:tabular-nums; white-space:nowrap; }}
 .who {{ font-weight:600; padding:0 .45rem; border-radius:4px; color:#fff; white-space:nowrap; height:1.5rem; }}
 .body {{ flex:1; min-width:0; }}
 .note {{ color:#8a5a00; font-size:.9rem; margin-top:.25rem; }}
 .note-btn {{ border:none; background:none; cursor:pointer; padding:.1rem .3rem; opacity:.5; font-size:1rem; flex:none; }}
 .note-btn:hover {{ opacity:1; }}
 .empty {{ color:var(--muted); padding:1rem 0; }}
</style>
</head>
<body>
<h1>Транскрипт: {title}</h1>

<div class="meta">{meta_rows}</div>
{warning}

<h2>Инфографика</h2>
<div class="charts"><img alt="Таймлайн реплик" src="data:image/png;base64,{timeline}"></div>
<div class="charts">
  <img alt="Доля времени речи" src="data:image/png;base64,{share}">
  <img alt="Темп речи" src="data:image/png;base64,{wpm}">
</div>

<h2>Транскрипт</h2>
{player}
<div class="tools">
  <input type="search" id="q" placeholder="Поиск по тексту">
  <span id="filters"></span>
</div>
<div id="list"></div>

<script type="application/json" id="data">{payload}</script>
<script>
(function () {{
  var raw = document.getElementById('data').textContent;
  var model = JSON.parse(raw);
  var rows = model.segments, colors = model.colors;
  var list = document.getElementById('list');
  var query = document.getElementById('q');
  var filters = document.getElementById('filters');
  var audio = document.querySelector('audio');
  var who = '';

  // Переименования говорящих и заметки к репликам живут только в этом
  // браузере (localStorage, ключ по пути к файлу отчёта) — сам HTML-файл
  // не меняется, поэтому пересылка отчёта коллеге не тянет за собой чужие
  // правки. Некоторые браузеры ограничивают localStorage для file://,
  // тогда правки не переживут закрытие вкладки — это единственный минус
  // отказа от сервера.
  var storeKey = 'transcript-report:' + location.pathname;
  var renames = {{}};
  var notes = {{}};
  try {{ renames = JSON.parse(localStorage.getItem(storeKey + ':renames') || '{{}}'); }} catch (e) {{}}
  try {{ notes = JSON.parse(localStorage.getItem(storeKey + ':notes') || '{{}}'); }} catch (e) {{}}

  function saveRenames() {{ try {{ localStorage.setItem(storeKey + ':renames', JSON.stringify(renames)); }} catch (e) {{}} }}
  function saveNotes() {{ try {{ localStorage.setItem(storeKey + ':notes', JSON.stringify(notes)); }} catch (e) {{}} }}
  function displayName(speaker) {{ return renames[speaker] || speaker; }}
  // start у сегментов не повторяется, этого достаточно для стабильного ключа.
  function noteKey(r) {{ return r.speaker + '@' + r.start; }}

  function ts(value) {{
    var m = Math.floor(value / 60), s = Math.floor(value % 60);
    return (m < 10 ? '0' : '') + m + ':' + (s < 10 ? '0' : '') + s;
  }}

  var names = [];
  rows.forEach(function (r) {{ if (names.indexOf(r.speaker) < 0) names.push(r.speaker); }});

  function renderFilters() {{
    filters.textContent = '';
    [''].concat(names).forEach(function (name) {{
      var group = document.createElement('span');
      group.className = 'filter-group';

      var b = document.createElement('button');
      b.textContent = name ? displayName(name) : 'Все';
      b.className = name === who ? 'on' : '';
      b.onclick = function () {{
        who = name;
        renderFilters();
        render();
      }};
      group.appendChild(b);

      if (name) {{
        var edit = document.createElement('button');
        edit.className = 'edit';
        edit.textContent = '✎';
        edit.title = 'Переименовать говорящего';
        edit.onclick = function (e) {{
          e.stopPropagation();
          var next = prompt('Имя для ' + name + ':', displayName(name));
          if (next === null) return;
          next = next.trim();
          if (next) {{ renames[name] = next; }} else {{ delete renames[name]; }}
          saveRenames();
          renderFilters();
          render();
        }};
        group.appendChild(edit);
      }}
      filters.appendChild(group);
    }});
  }}

  function render() {{
    var q = query.value.toLowerCase();
    list.textContent = '';
    var shown = 0;
    rows.forEach(function (r) {{
      if (who && r.speaker !== who) return;
      if (q && r.text.toLowerCase().indexOf(q) < 0) return;
      shown++;
      var key = noteKey(r);
      var row = document.createElement('div');
      row.className = 'row' + (notes[key] ? ' noted' : '');

      var time = document.createElement('span');
      time.className = 'ts';
      time.textContent = ts(r.start) + '–' + ts(r.end);

      var tag = document.createElement('span');
      tag.className = 'who';
      tag.style.background = colors[r.speaker] || '#888';
      // textContent, не innerHTML: транскрипт — недоверенный текст.
      tag.textContent = displayName(r.speaker);

      var body = document.createElement('span');
      body.className = 'body';
      var text = document.createElement('span');
      text.textContent = r.text;
      body.appendChild(text);
      if (notes[key]) {{
        var note = document.createElement('div');
        note.className = 'note';
        note.textContent = '📝 ' + notes[key];
        body.appendChild(note);
      }}

      var noteBtn = document.createElement('button');
      noteBtn.className = 'note-btn';
      noteBtn.title = 'Заметка к реплике';
      noteBtn.textContent = notes[key] ? '📝' : '📝+';
      noteBtn.onclick = function (e) {{
        e.stopPropagation();
        var next = prompt('Заметка к реплике:', notes[key] || '');
        if (next === null) return;
        next = next.trim();
        if (next) {{ notes[key] = next; }} else {{ delete notes[key]; }}
        saveNotes();
        render();
      }};

      row.appendChild(time); row.appendChild(tag); row.appendChild(body); row.appendChild(noteBtn);
      row.onclick = function () {{
        if (!audio) return;
        audio.currentTime = r.start;
        audio.play();
        Array.prototype.forEach.call(list.children, function (x) {{ x.classList.remove('play'); }});
        row.classList.add('play');
      }};
      list.appendChild(row);
    }});
    if (!shown) {{
      var none = document.createElement('p');
      none.className = 'empty';
      none.textContent = 'Ничего не найдено.';
      list.appendChild(none);
    }}
  }}

  query.oninput = render;
  renderFilters();
  render();
}})();
</script>
</body>
</html>
"""


def generate_report(
    segments: list[TranscriptSegment],
    stats: list[SpeakerStats],
    meta: dict,
    out_path: Path,
    audio_href: str | None = None,
    warning: str | None = None,
) -> None:
    speakers = [s.speaker for s in stats] or sorted({s.speaker for s in segments})
    colors = _colors(speakers)

    meta_rows = "".join(
        f"<div><b>{html.escape(str(k))}</b><span>{html.escape(str(v))}</span></div>"
        for k, v in meta.items()
    )
    warning_html = (
        f'<div class="meta warn" style="margin-top:.7rem">{html.escape(warning)}</div>'
        if warning else ""
    )
    player = (
        f'<audio controls preload="none" src="{html.escape(audio_href, quote=True)}"></audio>'
        if audio_href else ""
    )

    payload = json.dumps(
        {
            "colors": colors,
            "segments": [
                {"start": round(s.start, 3), "end": round(s.end, 3), "speaker": s.speaker, "text": s.text}
                for s in segments
            ],
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")  # чтобы "</script>" внутри данных не закрыл тег

    page = _PAGE.format(
        title=html.escape(str(meta.get("Файл", "аудио"))),
        meta_rows=meta_rows,
        warning=warning_html,
        timeline=_plot_timeline(segments, colors) if segments else "",
        share=_plot_share(stats, colors) if stats else "",
        wpm=_plot_wpm(stats, colors) if stats else "",
        player=player,
        payload=payload,
    )
    out_path.write_text(page, encoding="utf-8")
