
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import "./App.css";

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

  // null means all documents are selected.
  const [selectedDocumentIds, setSelectedDocumentIds] = useState(null);

  const [error, setError] = useState("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  // PDF preview state.
  const [previewDocument, setPreviewDocument] = useState(null);
  const [previewPage, setPreviewPage] = useState(1);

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

  // Fetch all documents from backend.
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

  // Upload an additional PDF.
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

  // Select or deselect a document.
  function handleDocumentToggle(documentId) {
    setSelectedDocumentIds((previous) => {
      const currentlySelected =
        previous === null
          ? documents.map((doc) => doc.document_id)
          : previous;

      const updated = currentlySelected.includes(documentId)
        ? currentlySelected.filter((id) => id !== documentId)
        : [...currentlySelected, documentId];

      if (updated.length === documents.length) {
        return null;
      }

      return updated;
    });
  }

  function handleSelectAll() {
    setSelectedDocumentIds(null);
  }

  // Open a PDF at a specific page.
  function handlePreview(documentId, page = 1) {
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

    setError("");
    setPreviewDocument(doc);
    setPreviewPage(Math.max(1, Number(page) || 1));
  }

  // Close PDF preview.
  function closePreview() {
    setPreviewDocument(null);
    setPreviewPage(1);
  }

  // Delete an individual PDF.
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

  // Ask a question using selected documents.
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

      // Omit document_ids to search all documents.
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
                        onClick={() =>
                          handlePreview(doc.document_id)
                        }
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

            {/* Question and conversation area */}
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
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {message.answer}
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
                                      source.pages?.[0] || 1
                                    )
                                  }
                                  disabled={!previewAvailable}
                                  title={
                                    previewAvailable
                                      ? "Open source in PDF preview"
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

        {/* PDF Preview Modal */}
        {previewDocument && (
          <div
            className="pdf-modal-overlay"
            onClick={closePreview}
          >
            <div
              className="pdf-modal"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="pdf-modal-header">
                <div>
                  <strong>{previewDocument.filename}</strong>
                  <p>Page {previewPage}</p>
                </div>

                <button
                  onClick={closePreview}
                  className="close-preview"
                  title="Close preview"
                >
                  ×
                </button>
              </div>

              <iframe
                key={`${previewDocument.document_id}-${previewPage}`}
                src={`${API_URL}/documents/${previewDocument.document_id}/pdf#page=${previewPage}`}
                title="PDF Preview"
                className="pdf-frame"
              />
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
