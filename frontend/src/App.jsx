import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import * as pdfjsLib from "pdfjs-dist";
import pdfjsWorker from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import "./App.css";
import "katex/dist/katex.min.css";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfjsWorker;

const API_URL = "http://127.0.0.1:8000";

function createConversation() {
  return {
    id: crypto.randomUUID(),
    title: "New conversation",
    messages: [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
  };
}

function App() {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const [checkingDocuments, setCheckingDocuments] = useState(true);
  const [selectedDocumentIds, setSelectedDocumentIds] = useState(null);

  const [error, setError] = useState("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  // PDF preview state.
  const [previewDocument, setPreviewDocument] = useState(null);
  const [previewPage, setPreviewPage] = useState(1);
  const [previewPageInput, setPreviewPageInput] = useState("1");
  const [previewZoom, setPreviewZoom] = useState(100);
  const [previewFullscreen, setPreviewFullscreen] = useState(false);
  const [previewLocations, setPreviewLocations] = useState([]);

  // PDF.js state.
  const [pdfInstance, setPdfInstance] = useState(null);
  const [highlightBoxes, setHighlightBoxes] = useState([]);
  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfError, setPdfError] = useState("");

  const canvasRef = useRef(null);
  const renderTaskRef = useRef(null);

  const [chatState, setChatState] = useState(() => {
    try {
      const savedConversations = JSON.parse(
        localStorage.getItem("documind_conversations")
      );

      if (
        Array.isArray(savedConversations) &&
        savedConversations.length > 0
      ) {
        const savedActiveId = localStorage.getItem(
          "documind_active_conversation"
        );

        return {
          conversations: savedConversations,
          activeId: savedConversations.some(
            (chat) => chat.id === savedActiveId
          )
            ? savedActiveId
            : savedConversations[0].id,
        };
      }

      const oldMessages = JSON.parse(
        localStorage.getItem("documind_messages")
      );

      const initialChat = createConversation();

      if (Array.isArray(oldMessages) && oldMessages.length > 0) {
        initialChat.messages = oldMessages;
        initialChat.title = oldMessages[0].question.slice(0, 35);

        if (oldMessages[0].question.length > 35) {
          initialChat.title += "...";
        }
      }

      return {
        conversations: [initialChat],
        activeId: initialChat.id,
      };
    } catch {
      const initialChat = createConversation();

      return {
        conversations: [initialChat],
        activeId: initialChat.id,
      };
    }
  });

  const activeConversation =
    chatState.conversations.find(
      (chat) => chat.id === chatState.activeId
    ) || null;

  const messages = activeConversation?.messages || [];
  const allSelected = selectedDocumentIds === null;

  const selectedCount = allSelected
    ? documents.length
    : selectedDocumentIds.length;

  // Fetch documents.
  async function fetchDocuments() {
    setCheckingDocuments(true);

    try {
      const response = await fetch(`${API_URL}/documents`);

      if (!response.ok) {
        throw new Error("Unable to fetch documents.");
      }

      const data = await response.json();
      const fetchedDocuments = data.documents || [];

      setDocuments(fetchedDocuments);

      setSelectedDocumentIds((previous) => {
        if (previous === null) return null;

        return previous.filter((id) =>
          fetchedDocuments.some((doc) => doc.document_id === id)
        );
      });
    } catch (err) {
      console.error("Document fetch failed:", err);
      setError(err.message);
    } finally {
      setCheckingDocuments(false);
    }
  }

  useEffect(() => {
    fetchDocuments();
  }, []);

  // Persist conversations.
  useEffect(() => {
    localStorage.setItem(
      "documind_conversations",
      JSON.stringify(chatState.conversations)
    );

    localStorage.setItem(
      "documind_active_conversation",
      chatState.activeId
    );
  }, [chatState]);

  function handleNewChat() {
    const newChat = createConversation();

    setChatState((previous) => ({
      conversations: [newChat, ...previous.conversations],
      activeId: newChat.id,
    }));

    setQuestion("");
    setError("");
  }

  function handleSelectChat(chatId) {
    setChatState((previous) => ({
      ...previous,
      activeId: chatId,
    }));

    setQuestion("");
    setError("");
  }

  function handleDeleteChat(e, chatId) {
    e.stopPropagation();

    setChatState((previous) => {
      const remaining = previous.conversations.filter(
        (chat) => chat.id !== chatId
      );

      if (remaining.length === 0) {
        const newChat = createConversation();

        return {
          conversations: [newChat],
          activeId: newChat.id,
        };
      }

      return {
        conversations: remaining,
        activeId:
          previous.activeId === chatId
            ? remaining[0].id
            : previous.activeId,
      };
    });

    setQuestion("");
    setError("");
  }

  // Upload PDF.
  async function handleUpload() {
    if (!file || uploading) return;

    setUploading(true);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed.");
      }

      setFile(null);

      setSelectedDocumentIds((previous) => {
        if (previous === null) return null;
        return [...previous, data.document_id];
      });

      await fetchDocuments();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  function handleDocumentToggle(documentId) {
    setSelectedDocumentIds((previous) => {
      const currentlySelected =
        previous === null
          ? documents.map((doc) => doc.document_id)
          : previous;

      const updated = currentlySelected.includes(documentId)
        ? currentlySelected.filter((id) => id !== documentId)
        : [...currentlySelected, documentId];

      return updated.length === documents.length ? null : updated;
    });
  }

  function handleSelectAll() {
    setSelectedDocumentIds(null);
  }

  // Open PDF preview. Pass source locations when opening from a citation.
  function handlePreview(documentId, page = 1, locations = []) {
    const doc = documents.find(
      (item) => item.document_id === documentId
    );

    if (!doc) {
      setError("Document not found.");
      return;
    }

    if (!doc.preview_available) {
      setError("PDF preview unavailable. Please re-upload this document.");
      return;
    }

    const targetPage = Math.min(
      Math.max(1, Number(page) || 1),
      doc.pages
    );

    setError("");
    setPdfError("");
    setPdfInstance(null);
    setPreviewDocument(doc);
    setPreviewPage(targetPage);
    setPreviewPageInput(String(targetPage));
    setPreviewZoom(100);
    setPreviewFullscreen(false);
    setPreviewLocations(Array.isArray(locations) ? locations : []);
    setHighlightBoxes([]);
  }

  function closePreview() {
    if (renderTaskRef.current) {
      renderTaskRef.current.cancel();
      renderTaskRef.current = null;
    }

    setPreviewDocument(null);
    setPdfInstance(null);
    setPreviewPage(1);
    setPreviewPageInput("1");
    setPreviewZoom(100);
    setPreviewFullscreen(false);
    setPreviewLocations([]);
    setHighlightBoxes([]);
    setPdfError("");
  }

  function changePreviewPage(page) {
    if (!previewDocument) return;

    const targetPage = Math.min(
      Math.max(1, Number(page) || 1),
      previewDocument.pages
    );

    setPreviewPage(targetPage);
    setPreviewPageInput(String(targetPage));
  }

  function goToPreviewPage() {
    if (!previewDocument) return;

    const page = Number.parseInt(previewPageInput, 10);

    if (
      !Number.isInteger(page) ||
      page < 1 ||
      page > previewDocument.pages
    ) {
      setPreviewPageInput(String(previewPage));
      return;
    }

    changePreviewPage(page);
  }

  function changeZoom(amount) {
    setPreviewZoom((previous) =>
      Math.min(200, Math.max(50, previous + amount))
    );
  }

  // Load the selected PDF using PDF.js.
  useEffect(() => {
    if (!previewDocument) return;

    let cancelled = false;
    let loadingTask;

    async function loadPdf() {
      setPdfLoading(true);
      setPdfError("");
      setPdfInstance(null);

      try {
        loadingTask = pdfjsLib.getDocument({
          url: `${API_URL}/documents/${previewDocument.document_id}/pdf`,
        });

        const pdf = await loadingTask.promise;

        if (!cancelled) {
          setPdfInstance(pdf);
        }
      } catch (err) {
        if (!cancelled) {
          console.error("PDF loading failed:", err);
          setPdfError("Unable to load this PDF. Please try again.");
        }
      } finally {
        if (!cancelled) {
          setPdfLoading(false);
        }
      }
    }

    loadPdf();

    return () => {
      cancelled = true;

      if (loadingTask) {
        loadingTask.destroy();
      }
    };
  }, [previewDocument]);

  // Render the selected page and calculate highlight positions.
  useEffect(() => {
    if (!pdfInstance || !canvasRef.current) return;

    let cancelled = false;

    async function renderPage() {
      try {
        if (renderTaskRef.current) {
          renderTaskRef.current.cancel();
          renderTaskRef.current = null;
        }

        setHighlightBoxes([]);

        const page = await pdfInstance.getPage(previewPage);

        if (cancelled) return;

        const scale = previewZoom / 100;
        const viewport = page.getViewport({ scale });

        const canvas = canvasRef.current;
        const context = canvas.getContext("2d");
        const pixelRatio = window.devicePixelRatio || 1;

        canvas.width = Math.floor(viewport.width * pixelRatio);
        canvas.height = Math.floor(viewport.height * pixelRatio);

        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;

        context.setTransform(
          pixelRatio,
          0,
          0,
          pixelRatio,
          0,
          0
        );

        const renderTask = page.render({
          canvasContext: context,
          viewport,
        });

        renderTaskRef.current = renderTask;

        await renderTask.promise;

        if (cancelled) return;

        // Convert PyMuPDF bounding boxes to PDF.js viewport coordinates.
        const boxes = previewLocations
          .filter((location) => location.page === previewPage)
          .map((location, index) => {
            const [x0, y0, x1, y1] = location.bbox;
            const pageTop = page.view[3];
            const pageLeft = page.view[0];

            const point1 = viewport.convertToViewportPoint(
              pageLeft + x0,
              pageTop - y0
            );
            const point2 = viewport.convertToViewportPoint(
              pageLeft + x1,
              pageTop - y1
            );

            return {
              id: index,
              left: Math.min(point1[0], point2[0]),
              top: Math.min(point1[1], point2[1]),
              width: Math.abs(point2[0] - point1[0]),
              height: Math.abs(point2[1] - point1[1]),
            };
          });

        setHighlightBoxes(boxes);
      } catch (err) {
        if (err?.name !== "RenderingCancelledException" && !cancelled) {
          console.error("PDF rendering failed:", err);
          setPdfError("Unable to render this PDF page.");
        }
      }
    }

    renderPage();

    return () => {
      cancelled = true;

      if (renderTaskRef.current) {
        renderTaskRef.current.cancel();
        renderTaskRef.current = null;
      }
    };
  }, [pdfInstance, previewPage, previewZoom, previewLocations]);

  // Keyboard shortcuts.
  useEffect(() => {
    if (!previewDocument) return;

    function handlePreviewKeyboard(e) {
      if (e.target.tagName === "INPUT") return;

      if (e.key === "Escape") {
        closePreview();
      }

      if (e.key === "ArrowRight") {
        e.preventDefault();
        changePreviewPage(previewPage + 1);
      }

      if (e.key === "ArrowLeft") {
        e.preventDefault();
        changePreviewPage(previewPage - 1);
      }
    }

    window.addEventListener("keydown", handlePreviewKeyboard);

    return () => {
      window.removeEventListener("keydown", handlePreviewKeyboard);
    };
  }, [previewDocument, previewPage]);

  // Delete document.
  async function handleDeleteDocument(documentId, filename) {
    const confirmed = window.confirm(
      `Delete "${filename}"? This will permanently remove the document from DocuMind.`
    );

    if (!confirmed) return;

    setError("");

    try {
      const response = await fetch(
        `${API_URL}/documents/${documentId}`,
        { method: "DELETE" }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to delete document.");
      }

      setDocuments((previous) =>
        previous.filter((doc) => doc.document_id !== documentId)
      );

      setSelectedDocumentIds((previous) =>
        previous === null
          ? null
          : previous.filter((id) => id !== documentId)
      );

      if (previewDocument?.document_id === documentId) {
        closePreview();
      }
    } catch (err) {
      setError(err.message);
    }
  }

  // Ask question.
  async function handleAsk() {
    if (
      !question.trim() ||
      documents.length === 0 ||
      selectedCount === 0 ||
      !activeConversation ||
      asking
    ) {
      return;
    }

    const currentQuestion = question.trim();
    const conversationId = activeConversation.id;

    setAsking(true);
    setError("");

    try {
      const requestBody = {
        question: currentQuestion,
      };

      if (!allSelected) {
        requestBody.document_ids = selectedDocumentIds;
      }

      const response = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(requestBody),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to get an answer.");
      }

      setChatState((previous) => ({
        ...previous,
        conversations: previous.conversations.map((chat) => {
          if (chat.id !== conversationId) return chat;

          const updatedMessages = [
            ...chat.messages,
            {
              question: currentQuestion,
              answer: data.answer,
              sources: data.sources || [],
            },
          ];

          let updatedTitle = chat.title;

          if (chat.messages.length === 0) {
            updatedTitle = currentQuestion.slice(0, 35);

            if (currentQuestion.length > 35) {
              updatedTitle += "...";
            }
          }

          return {
            ...chat,
            title: updatedTitle,
            messages: updatedMessages,
            updatedAt: Date.now(),
          };
        }),
      }));

      setQuestion("");
    } catch (err) {
      setError(err.message);
    } finally {
      setAsking(false);
    }
  }

  function handleFileChange(e) {
    const selectedFile = e.target.files[0];

    if (!selectedFile) return;

    if (!selectedFile.name.toLowerCase().endsWith(".pdf")) {
      setError("Please select a PDF file.");
      setFile(null);
      e.target.value = "";
      return;
    }

    setFile(selectedFile);
    setError("");
  }

  const sortedConversations = [...chatState.conversations].sort(
    (a, b) => b.updatedAt - a.updatedAt
  );

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">D</div>
          <h2>DocuMind</h2>
        </div>

        <button className="new-chat" onClick={handleNewChat}>
          + New conversation
        </button>

        <div className="sidebar-section">
          <p className="section-label">WORKSPACE</p>

          <div className="sidebar-item active">
            ▤ Document chat
          </div>

          <div className="sidebar-item">
            ◷ Recent conversations
          </div>

          <p className="section-label conversation-heading">
            YOUR CONVERSATIONS
          </p>

          <div className="conversation-list">
            {sortedConversations.map((chat) => (
              <div
                key={chat.id}
                className={`conversation-sidebar-item ${
                  chat.id === chatState.activeId ? "selected" : ""
                }`}
                onClick={() => handleSelectChat(chat.id)}
              >
                <span className="conversation-title">
                  {chat.title}
                </span>

                <button
                  className="delete-chat"
                  title="Delete conversation"
                  onClick={(e) => handleDeleteChat(e, chat.id)}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="profile-icon">A</div>
          <div>
            <strong>My Workspace</strong>
            <p>Personal workspace</p>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <span className="breadcrumb">Workspace</span>
            <span className="separator"> / </span>
            <strong>Document chat</strong>
          </div>

          <div className="status">
            <span className="status-dot"></span>
            AI Assistant
          </div>
        </header>

        <section className="chat-area">
          <div className="welcome">
            <div className="welcome-icon">✳</div>

            <p className="eyebrow">YOUR AI STUDY ASSISTANT</p>

            <h1>Understand your documents.</h1>

            <p className="subtitle">
              Upload PDFs, ask questions, and get answers grounded
              in your documents.
            </p>

            {/* Document upload */}
            <div className="upload-box">
              <div className="upload-icon">↑</div>

              <h3>Upload a PDF</h3>
              <p>Add documents to your workspace.</p>

              <input
                type="file"
                accept=".pdf,application/pdf"
                id="pdf-upload"
                hidden
                onChange={handleFileChange}
                disabled={uploading}
              />

              <button
                className="upload-button"
                disabled={uploading}
                onClick={() =>
                  window.document.getElementById("pdf-upload").click()
                }
              >
                Choose PDF
              </button>

              {file && (
                <>
                  <p>Selected: {file.name}</p>

                  <button
                    className="upload-button"
                    onClick={handleUpload}
                    disabled={uploading}
                  >
                    {uploading ? "Processing PDF..." : "Upload PDF"}
                  </button>
                </>
              )}

              {error && <p className="error-message">{error}</p>}

              <span className="file-hint">PDF documents only</span>
            </div>

            {/* Document library */}
            <div className="document-library">
              <div className="document-library-header">
                <div>
                  <h2>Your documents</h2>
                  <p>
                    {checkingDocuments
                      ? "Loading documents..."
                      : `${documents.length} PDF${documents.length !== 1 ? "s" : ""} in your workspace`}
                  </p>
                </div>

                {documents.length > 0 && (
                  <button
                    className="select-all-button"
                    onClick={handleSelectAll}
                  >
                    Select all
                  </button>
                )}
              </div>

              {!checkingDocuments && documents.length === 0 && (
                <p className="empty-documents">
                  No documents uploaded yet.
                </p>
              )}

              <div className="document-list">
                {documents.map((doc) => {
                  const isSelected =
                    allSelected ||
                    selectedDocumentIds.includes(doc.document_id);

                  return (
                    <div
                      className={`document-item ${
                        isSelected ? "document-selected" : ""
                      }`}
                      key={doc.document_id}
                    >
                      <label className="document-checkbox">
                        <input
                          type="checkbox"
                          checked={isSelected}
                          onChange={() =>
                            handleDocumentToggle(doc.document_id)
                          }
                        />

                        <span className="document-icon">PDF</span>

                        <span className="document-info">
                          <strong>{doc.filename}</strong>
                          <small>
                            {doc.pages} pages · {doc.chunks} chunks
                          </small>
                        </span>
                      </label>

                      <button
                        className="preview-document"
                        onClick={() => handlePreview(doc.document_id)}
                        disabled={!doc.preview_available}
                        title={
                          doc.preview_available
                            ? "Preview PDF"
                            : "Re-upload to enable preview"
                        }
                      >
                        Preview
                      </button>

                      <button
                        className="delete-document"
                        title={`Delete ${doc.filename}`}
                        onClick={() =>
                          handleDeleteDocument(
                            doc.document_id,
                            doc.filename
                          )
                        }
                      >
                        ×
                      </button>
                    </div>
                  );
                })}
              </div>

              {documents.length > 0 && (
                <p className="selection-hint">
                  {allSelected
                    ? "All documents selected for search."
                    : `${selectedCount} of ${documents.length} documents selected.`}
                </p>
              )}
            </div>

            {/* Conversation area */}
            {documents.length > 0 && (
              <div className="question-section">
                {messages.length === 0 && (
                  <>
                    <h2>Ask your documents</h2>
                    <p>What would you like to know?</p>
                  </>
                )}

                <div className="conversation-history">
                  {messages.map((message, index) => (
                    <div className="conversation-item" key={index}>
                      <div className="user-message">
                        <strong>You</strong>
                        <p>{message.question}</p>
                      </div>

                      <div className="answer-box">
                        <h3>DocuMind</h3>

                        <div className="answer-text markdown-content">
                          <ReactMarkdown
                            remarkPlugins={[remarkGfm, remarkMath]}
                            rehypePlugins={[rehypeKatex]}
                          >
                            {message.content}
                          </ReactMarkdown>
                        </div>

                        {message.sources?.length > 0 && (
                          <div className="sources">
                            <h4>Sources</h4>

                            {message.sources.map((source, sourceIndex) => {
                              const sourceDocument = documents.find(
                                (doc) =>
                                  doc.document_id === source.document_id
                              );

                              const previewAvailable =
                                sourceDocument?.preview_available;

                              return (
                                <button
                                  className="source-item clickable-source"
                                  key={sourceIndex}
                                  onClick={() =>
                                    handlePreview(
                                      source.document_id,
                                      source.pages?.[0] || 1,
                                      source.locations || []
                                    )
                                  }
                                  disabled={!previewAvailable}
                                  title={
                                    previewAvailable
                                      ? "Open source with highlighted passages"
                                      : "Re-upload this PDF to enable preview"
                                  }
                                >
                                  <strong>
                                    {source.filename || "Document"}
                                  </strong>

                                  <span>
                                    Chunk {source.chunk_index} · Pages{" "}
                                    {source.pages?.join(", ") || "N/A"}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="question-input">
                  <textarea
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        handleAsk();
                      }
                    }}
                    placeholder={
                      selectedCount === 0
                        ? "Select at least one document first..."
                        : "Ask anything about your documents..."
                    }
                    rows={3}
                    disabled={asking || selectedCount === 0}
                  />

                  <button
                    className="upload-button"
                    onClick={handleAsk}
                    disabled={
                      asking ||
                      !question.trim() ||
                      selectedCount === 0
                    }
                  >
                    {asking ? "Thinking..." : "Ask question"}
                  </button>
                </div>

                {error && <p className="error-message">{error}</p>}
              </div>
            )}

            {!checkingDocuments && documents.length === 0 && (
              <div className="suggestions">
                <p>WHAT YOU CAN DO</p>

                <div className="suggestion-list">
                  <div>⌕ <span>Find important information</span></div>
                  <div>≡ <span>Summarise complex sections</span></div>
                  <div>↗ <span>Explore specific topics</span></div>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* PDF.js Preview Modal */}
        {previewDocument && (
          <div
            className="pdf-modal-overlay"
            onClick={closePreview}
          >
            <div
              className={`pdf-modal ${
                previewFullscreen ? "pdf-fullscreen" : ""
              }`}
              onClick={(e) => e.stopPropagation()}
            >
              <div className="pdf-modal-header">
                <div className="pdf-file-details">
                  <strong>{previewDocument.filename}</strong>
                  <p>
                    PDF Document · {previewDocument.pages} pages
                  </p>
                </div>

                <div className="pdf-header-actions">
                  <button
                    className="fullscreen-button"
                    onClick={() =>
                      setPreviewFullscreen((previous) => !previous)
                    }
                    title={
                      previewFullscreen
                        ? "Exit fullscreen"
                        : "Fullscreen"
                    }
                  >
                    {previewFullscreen ? "⤢ Exit" : "⛶ Fullscreen"}
                  </button>

                  <button
                    onClick={closePreview}
                    className="close-preview"
                    title="Close preview"
                  >
                    ×
                  </button>
                </div>
              </div>

              <div className="pdf-toolbar">
                <div className="pdf-toolbar-group">
                  <button
                    className="pdf-control"
                    onClick={() => changePreviewPage(previewPage - 1)}
                    disabled={previewPage <= 1}
                    title="Previous page"
                  >
                    ←
                  </button>

                  <input
                    type="number"
                    className="pdf-page-input"
                    min="1"
                    max={previewDocument.pages}
                    value={previewPageInput}
                    onChange={(e) =>
                      setPreviewPageInput(e.target.value)
                    }
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        goToPreviewPage();
                        e.currentTarget.blur();
                      }
                    }}
                    onBlur={goToPreviewPage}
                  />

                  <span className="pdf-page-total">
                    / {previewDocument.pages}
                  </span>

                  <button
                    className="pdf-control"
                    onClick={() => changePreviewPage(previewPage + 1)}
                    disabled={previewPage >= previewDocument.pages}
                    title="Next page"
                  >
                    →
                  </button>

                  <button
                    className="pdf-control pdf-go-button"
                    onClick={goToPreviewPage}
                  >
                    Go
                  </button>
                </div>

                <div className="pdf-toolbar-divider"></div>

                <div className="pdf-toolbar-group">
                  <button
                    className="pdf-control"
                    onClick={() => changeZoom(-25)}
                    disabled={previewZoom <= 50}
                    title="Zoom out"
                  >
                    −
                  </button>

                  <button
                    className="pdf-zoom-value"
                    onClick={() => setPreviewZoom(100)}
                    title="Reset zoom"
                  >
                    {previewZoom}%
                  </button>

                  <button
                    className="pdf-control"
                    onClick={() => changeZoom(25)}
                    disabled={previewZoom >= 200}
                    title="Zoom in"
                  >
                    +
                  </button>
                </div>

                <span className="pdf-keyboard-hint">
                  ← → Navigate · Esc Close
                </span>
              </div>

              <div className="pdf-viewer">
                {pdfLoading && (
                  <p className="pdf-loading">Loading PDF...</p>
                )}

                {pdfError && (
                  <p className="pdf-error">{pdfError}</p>
                )}

                <div className="pdf-page-wrapper">
                  <div className="pdf-canvas-container">
                    <canvas
                      ref={canvasRef}
                      className="pdf-canvas"
                    />

                    <div className="pdf-highlight-layer">
                      {highlightBoxes.map((box) => (
                        <div
                          key={box.id}
                          className="pdf-highlight"
                          style={{
                            left: `${box.left}px`,
                            top: `${box.top}px`,
                            width: `${box.width}px`,
                            height: `${box.height}px`,
                          }}
                        />
                      ))}
                    </div>
                  </div>
                </div>

                {previewLocations.length > 0 && (
                  <div className="pdf-highlight-legend">
                    <span className="pdf-highlight-swatch"></span>
                    Retrieved source passage
                    <span>
                      {highlightBoxes.length > 0
                        ? `${highlightBoxes.length} highlighted block${highlightBoxes.length !== 1 ? "s" : ""}`
                        : "No highlighted blocks on this page"}
                    </span>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        <footer className="footer">
          <p>DocuMind · AI-powered document understanding</p>
        </footer>
      </main>
    </div>
  );
}

export default App;