(function () {
  const messages = document.getElementById("messages");
  const form = document.getElementById("chat-form");
  const input = document.getElementById("message-input");
  const sendButton = document.getElementById("send-button");
  const clearButton = document.getElementById("clear-history");
  const status = document.getElementById("status");
  const imageInput = document.getElementById("image-input");
  const imageButton = document.getElementById("image-button");
  const imagePreview = document.getElementById("image-preview");
  const imagePreviewThumb = document.getElementById("image-preview-thumb");
  const removeImageButton = document.getElementById("remove-image");
  const authPanel = document.getElementById("auth-panel");
  const authForm = document.getElementById("auth-form");
  const authEmail = document.getElementById("auth-email");
  const authPassword = document.getElementById("auth-password");
  const authStatus = document.getElementById("auth-status");
  const demoCredentials = document.getElementById("demo-credentials");
  const registerButton = document.getElementById("register-button");
  const workspace = document.getElementById("workspace");
  const knowledgeBaseSelect = document.getElementById("knowledge-base");
  const createKnowledgeBaseButton = document.getElementById("create-knowledge-base");
  const documentInput = document.getElementById("document-input");
  const documentButton = document.getElementById("document-button");
  const documentStatus = document.getElementById("document-status");
  const logoutButton = document.getElementById("logout-button");
  const recommendToggle = document.getElementById("recommend-toggle");
  const recommendPanel = document.getElementById("recommend-panel");
  const recommendForm = document.getElementById("recommend-form");
  const recCuisines = document.getElementById("rec-cuisines");
  const recIngredients = document.getElementById("rec-ingredients");
  const recDislikes = document.getElementById("rec-dislikes");
  const recStrategy = document.getElementById("rec-strategy");
  const recStatus = document.getElementById("rec-status");
  const recResults = document.getElementById("rec-results");
  const tokenKey = "chefmind-access-token";
  const knowledgeBaseKey = "chefmind-knowledge-base-id";

  let accessToken = localStorage.getItem(tokenKey);
  let currentUser = null;
  let knowledgeBaseId = null;
  let threadId = null;
  let pendingImageUrl = null;

  function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
    return fetch(url, { ...options, headers });
  }

  async function loadDemoCredentials() {
    try {
      const response = await fetch("/api/v1/auth/default-account");
      if (!response.ok) throw new Error(`请求失败 (${response.status})`);
      const result = await response.json();
      if (!result.enabled) return;
      demoCredentials.textContent =
        `初始账号：${result.username}　密码：${result.password}`;
      demoCredentials.hidden = false;
    } catch (error) {
      authStatus.textContent = `无法加载初始账号信息：${error.message}`;
    }
  }

  function contentText(content) {
    if (typeof content === "string") return content;
    if (Array.isArray(content)) {
      return content
        .map((part) => (typeof part === "string" ? part : part.text || ""))
        .filter(Boolean)
        .join("\n");
    }
    return "";
  }

  function addMessage(role, content) {
    const welcome = messages.querySelector(".welcome");
    if (welcome) welcome.remove();
    const article = document.createElement("article");
    article.className = `message ${role}`;
    article.setAttribute("aria-label", role === "user" ? "你" : "ChefMind AI");
    article.textContent = contentText(content);
    messages.appendChild(article);
    messages.scrollTop = messages.scrollHeight;
    return article;
  }

  function showWelcome() {
    messages.replaceChildren();
    const welcome = document.createElement("div");
    const greeting = document.createElement("strong");
    const prompt = document.createElement("span");
    welcome.className = "welcome";
    greeting.textContent = "你好，我是 ChefMind AI。";
    prompt.textContent = "试试问：“鸡蛋和番茄可以做什么？怎么做？”";
    welcome.append(greeting, prompt);
    messages.appendChild(welcome);
  }

  function handleFrame(frame, assistantMessage) {
    const data = frame
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim())
      .join("\n");
    if (!data) return;

    const event = JSON.parse(data);
    if (event.type === "token") {
      assistantMessage.textContent += contentText(event.content);
      messages.scrollTop = messages.scrollHeight;
    } else if (event.type === "error") {
      throw new Error(event.message);
    }
  }

  function startThread() {
    const key = `chefmind-thread-${currentUser.id}-${knowledgeBaseId}`;
    threadId = sessionStorage.getItem(key) || crypto.randomUUID();
    sessionStorage.setItem(key, threadId);
  }

  async function loadHistory() {
    if (!threadId) return;
    try {
      const response = await apiFetch(
        `/api/v1/chat/messages?thread_id=${encodeURIComponent(threadId)}`
      );
      if (!response.ok) throw new Error(`加载历史失败 (${response.status})`);
      const result = await response.json();
      showWelcome();
      result.messages.forEach((item) => addMessage(item.role, item.content));
    } catch (error) {
      status.textContent = error.message;
    }
  }

  async function loadKnowledgeBases(preferredId) {
    const response = await apiFetch("/api/v1/knowledge/bases");
    if (!response.ok) throw new Error(`加载知识库失败 (${response.status})`);
    const result = await response.json();
    const bases = result.knowledge_bases;
    if (!bases.length) throw new Error("请先创建或加入一个知识库。");

    const storedId = localStorage.getItem(knowledgeBaseKey);
    const selected =
      bases.find((base) => String(base.id) === String(preferredId)) ||
      bases.find((base) => String(base.id) === String(storedId)) ||
      bases.find((base) => base.role === "owner") ||
      bases[0];
    knowledgeBaseSelect.replaceChildren();
    for (const base of bases) {
      const option = document.createElement("option");
      option.value = base.id;
      option.textContent = base.name;
      knowledgeBaseSelect.appendChild(option);
    }
    knowledgeBaseId = Number(selected.id);
    knowledgeBaseSelect.value = String(knowledgeBaseId);
    localStorage.setItem(knowledgeBaseKey, String(knowledgeBaseId));
  }

  async function enterWorkspace(user, preferredKnowledgeBaseId) {
    currentUser = user;
    await loadKnowledgeBases(preferredKnowledgeBaseId);
    authPanel.hidden = true;
    workspace.hidden = false;
    startThread();
    await loadHistory();
  }

  async function authenticate(path) {
    authStatus.textContent = "";
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email: authEmail.value,
        password: authPassword.value,
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || `请求失败 (${response.status})`);
    accessToken = result.access_token;
    currentUser = result.user;
    localStorage.setItem(tokenKey, accessToken);
    await enterWorkspace(currentUser, result.default_knowledge_base_id);
  }

  authForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await authenticate("/api/v1/auth/login");
    } catch (error) {
      authStatus.textContent = error.message;
    }
  });

  registerButton.addEventListener("click", async () => {
    try {
      await authenticate("/api/v1/auth/register");
    } catch (error) {
      authStatus.textContent = error.message;
    }
  });

  knowledgeBaseSelect.addEventListener("change", async () => {
    knowledgeBaseId = Number(knowledgeBaseSelect.value);
    localStorage.setItem(knowledgeBaseKey, String(knowledgeBaseId));
    startThread();
    await loadHistory();
  });

  createKnowledgeBaseButton.addEventListener("click", async () => {
    const name = window.prompt("知识库名称");
    if (!name || !name.trim()) return;
    try {
      const response = await apiFetch("/api/v1/knowledge/bases", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim() }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "创建知识库失败");
      await loadKnowledgeBases(result.id);
      startThread();
      await loadHistory();
    } catch (error) {
      status.textContent = error.message;
    }
  });

  function splitList(value) {
    return value
      .split(/[,，、;；\s]+/)
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function renderRecommendations(result) {
    recResults.replaceChildren();
    if (!result.recommendations.length) {
      const empty = document.createElement("p");
      empty.textContent = "没有找到符合条件的菜谱，请放宽忌口条件后再试。";
      recResults.appendChild(empty);
      return;
    }
    for (const item of result.recommendations) {
      const card = document.createElement("article");
      card.className = "rec-card";
      const title = document.createElement("strong");
      title.textContent = `${item.name} · ${item.cuisine} · 匹配度 ${Number(item.score).toFixed(2)}`;
      const meta = document.createElement("span");
      meta.textContent = `食材：${item.ingredients.join("、")} ｜ 口味：${item.flavors.join("、")}`;
      const reason = document.createElement("span");
      reason.textContent = `推荐理由：${item.reason}`;
      card.append(title, meta, reason);
      recResults.appendChild(card);
    }
  }

  recommendToggle.addEventListener("click", () => {
    recommendPanel.hidden = !recommendPanel.hidden;
  });

  recommendForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = {
      likes_cuisines: splitList(recCuisines.value),
      likes_ingredients: splitList(recIngredients.value),
      dislikes_ingredients: splitList(recDislikes.value),
      top_k: 3,
      strategy: recStrategy.value,
    };
    if (!payload.likes_cuisines.length && !payload.likes_ingredients.length) {
      recStatus.textContent = "请至少填写喜欢的菜系或食材。";
      return;
    }
    recStatus.textContent = "计算中…";
    try {
      const response = await apiFetch("/api/v1/recommendations/recipes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || `请求失败 (${response.status})`);
      renderRecommendations(result);
      recStatus.textContent = `策略：${result.strategy_label}`;
    } catch (error) {
      recStatus.textContent = error.message;
    }
  });

  documentButton.addEventListener("click", () => documentInput.click());
  documentInput.addEventListener("change", async () => {
    const file = documentInput.files && documentInput.files[0];
    documentInput.value = "";
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    documentButton.disabled = true;
    documentStatus.textContent = "正在提交导入任务…";
    try {
      const response = await apiFetch(
        `/api/v1/knowledge/bases/${knowledgeBaseId}/documents`,
        { method: "POST", body }
      );
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "提交导入失败");
      documentStatus.textContent = `正在解析：${result.source}`;
      for (let attempt = 0; attempt < 120; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        const statusResponse = await apiFetch(
          `/api/v1/knowledge/documents/${encodeURIComponent(result.document_id)}`
        );
        if (!statusResponse.ok) throw new Error("查询导入状态失败");
        const document = await statusResponse.json();
        if (document.status === "completed") {
          documentStatus.textContent = `导入完成：${document.source}`;
          break;
        }
        if (document.status === "failed") {
          throw new Error(document.error || "文档解析失败");
        }
        documentStatus.textContent = `文档状态：${document.status}`;
      }
    } catch (error) {
      documentStatus.textContent = error.message;
    } finally {
      documentButton.disabled = false;
    }
  });

  function fileExtension(name) {
    const dot = name.lastIndexOf(".");
    return dot === -1 ? "jpg" : name.slice(dot + 1).toLowerCase();
  }

  async function uploadToOss(file) {
    const key = `users/${currentUser.id}/uploads/${crypto.randomUUID()}.${fileExtension(file.name)}`;
    const presignResponse = await apiFetch(
      `/api/v1/oss/presign?filename=${encodeURIComponent(key)}`
    );
    if (!presignResponse.ok)
      throw new Error(`获取上传签名失败 (${presignResponse.status})`);
    const { uploadUrl, contentType, accessUrl } = await presignResponse.json();
    const uploadResponse = await fetch(uploadUrl, {
      method: "PUT",
      headers: { "Content-Type": contentType },
      body: file,
    });
    if (!uploadResponse.ok)
      throw new Error(`图片上传失败 (${uploadResponse.status})`);
    return accessUrl;
  }

  imageButton.addEventListener("click", () => imageInput.click());
  imageInput.addEventListener("change", async () => {
    const file = imageInput.files && imageInput.files[0];
    imageInput.value = "";
    if (!file) return;

    imageButton.disabled = true;
    status.textContent = "正在上传图片…";
    try {
      pendingImageUrl = await uploadToOss(file);
      imagePreviewThumb.src = pendingImageUrl;
      imagePreview.hidden = false;
      status.textContent = "图片已就绪，发送时会一起交给模型识别";
    } catch (error) {
      pendingImageUrl = null;
      imagePreviewThumb.removeAttribute("src");
      imagePreview.hidden = true;
      status.textContent = error.message;
    } finally {
      imageButton.disabled = false;
    }
  });

  removeImageButton.addEventListener("click", () => {
    pendingImageUrl = null;
    imagePreviewThumb.removeAttribute("src");
    imagePreview.hidden = true;
    status.textContent = "已移除待发送的图片";
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = input.value.trim();
    if (!message) return;

    const imageUrl = pendingImageUrl;
    addMessage("user", message);
    const assistantMessage = addMessage("assistant", "");
    input.value = "";
    pendingImageUrl = null;
    imagePreviewThumb.removeAttribute("src");
    imagePreview.hidden = true;
    input.disabled = true;
    sendButton.disabled = true;
    status.textContent = "正在思考…";

    try {
      const response = await apiFetch("/api/v1/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          image_url: imageUrl,
          thread_id: threadId,
          knowledge_base_id: knowledgeBaseId,
        }),
      });
      if (!response.ok) throw new Error(`请求失败 (${response.status})`);
      if (!response.body) throw new Error("浏览器不支持读取流式响应。");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, "\n");
        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          handleFrame(buffer.slice(0, boundary), assistantMessage);
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");
        }
        if (done) break;
      }
      if (buffer.trim()) handleFrame(buffer, assistantMessage);
      status.textContent = "回答完成";
    } catch (error) {
      status.textContent = error.message;
      if (!assistantMessage.textContent) assistantMessage.textContent = "回答生成失败。";
    } finally {
      input.disabled = false;
      sendButton.disabled = false;
      input.focus();
    }
  });

  clearButton.addEventListener("click", async () => {
    clearButton.disabled = true;
    try {
      const response = await apiFetch(
        `/api/v1/chat/messages?thread_id=${encodeURIComponent(threadId)}`,
        { method: "DELETE" }
      );
      if (!response.ok) throw new Error(`清空失败 (${response.status})`);
      showWelcome();
      status.textContent = "对话记录已清空";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      clearButton.disabled = false;
    }
  });

  logoutButton.addEventListener("click", () => {
    localStorage.removeItem(tokenKey);
    accessToken = null;
    currentUser = null;
    knowledgeBaseId = null;
    threadId = null;
    workspace.hidden = true;
    authPanel.hidden = false;
    showWelcome();
  });

  async function restoreSession() {
    if (!accessToken) return;
    try {
      const response = await apiFetch("/api/v1/auth/me");
      if (!response.ok) throw new Error("Your session has expired.");
      const user = await response.json();
      await enterWorkspace(user, localStorage.getItem(knowledgeBaseKey));
    } catch {
      localStorage.removeItem(tokenKey);
      accessToken = null;
    }
  }

  loadDemoCredentials();
  restoreSession();
})();
