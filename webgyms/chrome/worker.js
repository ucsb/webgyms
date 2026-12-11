// This worker is private to the training profile. Only the Python environment calls it.
const tabSummary = t => ({id: t.id, window: t.windowId, position: t.index, active: t.active,
  title: t.title, url: t.url, pinned: t.pinned, muted: t.mutedInfo?.muted, group: t.groupId});
const bookmarkSummary = b => ({id: b.id, parent: b.parentId, title: b.title, url: b.url});
const downloadSummary = d => ({id: d.id, name: d.filename.split(/[\\/]/).pop(),
  url: d.finalUrl || d.url, state: d.state, paused: d.paused, error: d.error});

function integer(value, minimum = 0) {
  if (value === undefined || !/^\d+$/.test(String(value)) || !Number.isSafeInteger(Number(value)) || Number(value) < minimum)
    throw Error("Expected an integer of at least " + minimum);
  return Number(value);
}
function webUrl(value) {
  const url = new URL(value);
  if (!["https:", "http:"].includes(url.protocol)) throw Error("Expected an HTTP or HTTPS address");
  return url.href;
}

async function snapshot(tab) {
  const wins = await chrome.windows.getAll({populate: true, windowTypes: ["normal"]});
  return {tab: tab.id, window: tab.windowId, zoom: await chrome.tabs.getZoom(tab.id),
    windows: wins.map(w => ({id: w.id, focused: w.focused, state: w.state, width: w.width, height: w.height})),
    tabs: wins.flatMap(w => w.tabs.map(tabSummary)),
    groups: (await chrome.tabGroups.query({})).map(g => ({id: g.id, title: g.title, window: g.windowId, collapsed: g.collapsed}))};
}

// Map Playwright's page target to a stable Chrome tab ID even for duplicate URLs.
async function webgymsCommand({target, name, params: p}) {
  const targets = await chrome.debugger.getTargets();
  const id = targets.find(t => t.id === target)?.tabId;
  if (id === undefined) throw Error("Active training tab no longer exists");
  const tab = await chrome.tabs.get(id);
  let selected, result;
  switch (name) {
    case "state": {
      const state = await snapshot(tab);
      const byTab = new Map(targets.filter(t => t.type === "page").map(t => [t.tabId, t.id]));
      for (const item of state.tabs) item.target = byTab.get(item.id);
      return {result: state};
    }
    case "browser.activate_tab":
      selected = await chrome.tabs.update(integer(p.tab_id), {active: true});
      await chrome.windows.update(selected.windowId, {focused: true}); break;
    case "browser.duplicate_tab": selected = await chrome.tabs.duplicate(id); break;
    case "browser.pin_tab": case "browser.unpin_tab":
      await chrome.tabs.update(id, {pinned: name === "browser.pin_tab"}); break;
    case "browser.mute_tab": case "browser.unmute_tab":
      await chrome.tabs.update(id, {muted: name === "browser.mute_tab"}); break;
    case "browser.move_tab":
      await chrome.tabs.move(id, {index: integer(p.index)}); break;
    case "browser.move_tab_to_window":
      await chrome.tabs.move(id, {windowId: integer(p.window), index: -1});
      selected = await chrome.tabs.update(id, {active: true});
      await chrome.windows.update(selected.windowId, {focused: true}); break;
    case "browser.set_zoom": await chrome.tabs.setZoom(id, Number(p.percent) / 100); break;
    case "browser.group_tab": {
      const group = await chrome.tabs.group({tabIds: [id]});
      await chrome.tabGroups.update(group, {title: p.title}); result = group; break;
    }
    case "browser.add_tab_to_group": await chrome.tabs.group({tabIds: [id], groupId: integer(p.group)}); break;
    case "browser.ungroup_tab": await chrome.tabs.ungroup(id); break;
    case "browser.rename_group": await chrome.tabGroups.update(integer(p.group), {title: p.title}); break;
    case "browser.collapse_group": case "browser.expand_group":
      await chrome.tabGroups.update(integer(p.group), {collapsed: name === "browser.collapse_group"}); break;
    case "browser.new_window": {
      const w = await chrome.windows.create({url: "about:blank", focused: true}); selected = w.tabs[0]; break;
    }
    case "browser.switch_window": {
      const w = await chrome.windows.update(integer(p.window), {focused: true});
      [selected] = await chrome.tabs.query({windowId: w.id, active: true}); break;
    }
    case "browser.set_window_state":
      if (!["normal", "maximized", "minimized", "fullscreen"].includes(p.state)) throw Error("Invalid window state");
      await chrome.windows.update(tab.windowId, {state: p.state}); break;
    case "browser.resize_window":
      await chrome.windows.update(tab.windowId, {state: "normal"});
      await chrome.windows.update(tab.windowId, {width: integer(p.width, 1), height: integer(p.height, 1)}); break;
    case "browser.close_window": {
      const other = (await chrome.windows.getAll({windowTypes: ["normal"]})).find(w => w.id !== tab.windowId);
      if (!other) throw Error("Cannot close the last training window");
      await chrome.windows.remove(tab.windowId);
      await chrome.windows.update(other.id, {focused: true});
      [selected] = await chrome.tabs.query({windowId: other.id, active: true}); break;
    }
    case "browser.bookmark": result = bookmarkSummary(await chrome.bookmarks.create({title: tab.title, url: tab.url})); break;
    case "browser.search_bookmarks": result = (await chrome.bookmarks.search(p.query || {})).slice(0, 100).map(bookmarkSummary); break;
    case "browser.new_bookmark_folder": result = bookmarkSummary(await chrome.bookmarks.create({title: p.title})); break;
    case "browser.rename_bookmark": result = bookmarkSummary(await chrome.bookmarks.update(p.bookmark, {title: p.title})); break;
    case "browser.move_bookmark": result = bookmarkSummary(await chrome.bookmarks.move(p.bookmark, {parentId: p.folder})); break;
    case "browser.remove_bookmark": await chrome.bookmarks.remove(p.bookmark); break;
    case "browser.open_bookmark": {
      const [b] = await chrome.bookmarks.get(p.bookmark); await chrome.tabs.update(id, {url: webUrl(b.url)}); break;
    }
    case "browser.clear_history": await chrome.history.deleteAll(); break;
    case "browser.delete_history": await chrome.history.deleteUrl({url: webUrl(p.url)}); break;
    case "browser.search_history":
      result = (await chrome.history.search({text: p.query, maxResults: 100})).map(h => ({title: h.title, url: h.url})); break;
    case "browser.download": result = await chrome.downloads.download({url: webUrl(p.url), saveAs: false}); break;
    case "browser.list_downloads": result = (await chrome.downloads.search({limit: 100, orderBy: ["-startTime"]})).map(downloadSummary); break;
    case "browser.pause_download": await chrome.downloads.pause(integer(p.download)); break;
    case "browser.resume_download": await chrome.downloads.resume(integer(p.download)); break;
    case "browser.cancel_download": await chrome.downloads.cancel(integer(p.download)); break;
    case "browser.forget_download": result = await chrome.downloads.erase({id: integer(p.download)}); break;
    default: throw Error("Unsupported Chrome action " + name);
  }
  if (selected) {
    // New windows and duplicated tabs may be returned before their debugger target appears.
    for (let attempt = 0; attempt < 50; attempt++) {
      const t = (await chrome.debugger.getTargets()).find(t => t.tabId === selected.id && t.type === "page");
      if (t) return {selected: t.id, result};
      await new Promise(r => setTimeout(r, 20));
    }
    throw Error("Chrome did not create the selected tab target");
  }
  return {result};
}
