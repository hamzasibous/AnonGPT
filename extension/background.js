chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "pb-capture-selection",
    title: "Analyze in Private Brief (Hybrid AI)",
    contexts: ["selection", "page"],
  });
});

chrome.action.onClicked.addListener(async (tab) => {
  if (tab?.windowId) {
    await chrome.sidePanel.open({ windowId: tab.windowId });
  }
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== "pb-capture-selection") return;
  if (info.selectionText) {
    await chrome.storage.local.set({
      pbPendingClip: {
        title: tab?.title || "Web Clip",
        url: tab?.url || "",
        body: info.selectionText,
        capturedAt: Date.now(),
      },
    });
  }
  if (tab?.windowId) {
    await chrome.sidePanel.open({ windowId: tab.windowId });
  }
});
