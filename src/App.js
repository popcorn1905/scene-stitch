import React, { useState, useEffect } from "react";
import "./App.css";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [darkMode, setDarkMode] = useState(false);
  const [labels, setLabels] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Helper: Generate Google Shopping link for an item
  const generateShoppingLink = (item) =>
    `https://www.google.com/search?tbm=shop&q=${encodeURIComponent(item)}`;

  // File input handler
  const handleFileChange = (event) => {
    setSelectedFile(event.target.files[0]);
    setLabels([]);
    setError(null);
    console.log("File selected:", event.target.files[0]);
  };

  // Clear selected image and results
  const handleClear = () => {
    setSelectedFile(null);
    setLabels([]);
    setError(null);
  };

  // Copy detected items to clipboard
  const copyLabelsToClipboard = () => {
    if (labels.length === 0) return;
    navigator.clipboard.writeText(labels.join(", "));
    alert("Detected items copied to clipboard!");
  };

  // Upload file to backend and get labels
  const handleUpload = async () => {
    if (!selectedFile) {
      setError("Please select a file first!");
      return;
    }
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch("http://127.0.0.1:5000/analyze", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error("Failed to analyze image");
      }

      const data = await response.json();
      setLabels(data.labels || []);
    } catch (error) {
      setError("Error analyzing image: " + error.message);
    } finally {
      setLoading(false);
    }
  };

  // Dark mode toggle effect
  useEffect(() => {
    if (darkMode) {
      document.documentElement.classList.add("dark");
    } else {
      document.documentElement.classList.remove("dark");
    }
  }, [darkMode]);

  return (
    <div className="app-container">
      <header>
        <img src="/logo.png" alt="Scene Stitch" className="logo" />
        <h1>🎬 SCENE STITCH</h1>
        <p>Discover fashion and decor directly from your favorite movie scenes</p>
        {/* Dark mode toggle button */}
        <button
          className="dark-toggle-btn"
          onClick={() => setDarkMode(!darkMode)}
          aria-label="Toggle dark mode"
        >
          {darkMode ? "🌞 Light Mode" : "🌙 Dark Mode"}
        </button>
      </header>

      <section>
        <h2>🧠 What does it do?</h2>
        <p>
          Scene Stitch uses AI to identify fashion and accessories from images
          you upload — be it a movie screenshot or a scene from your favorite
          web series.
        </p>
        <p>
          Once uploaded, you'll get suggestions for similar real-world products
          you can shop or explore instantly.
        </p>
      </section>

      <div className="upload-section">
        {/* Hidden input */}
        <input
          type="file"
          id="fileInput"
          onChange={handleFileChange}
          style={{ display: "none" }}
        />

        {/* Button that triggers input */}
        <button onClick={() => document.getElementById("fileInput").click()}>
          📂 Select Image
        </button>

        {/* Upload button */}
        <button onClick={handleUpload} disabled={loading}>
          {loading ? "Analyzing..." : "🚀 Upload"}
        </button>

        {/* Clear selection button */}
        <button onClick={handleClear} disabled={loading || !selectedFile}>
          ❌ Clear
        </button>

        {/* Show error */}
        {error && <p style={{ color: "red" }}>{error}</p>}

        {/* Show selected file */}
        {selectedFile && <p>Selected: {selectedFile.name}</p>}

        {/* Show labels */}
        {labels.length > 0 && (
          <div>
            <h3>
              Detected Items:{" "}
              <button
                onClick={copyLabelsToClipboard}
                style={{ fontSize: "0.7rem", marginLeft: "10px" }}
              >
                📋 Copy
              </button>
            </h3>
            <ul>
              {labels.map((label, idx) => (
                <li key={idx}>
                  <a
                    href={generateShoppingLink(label)}
                    target="_blank"
                    rel="noopener noreferrer"
                    style={{ color: "#b0b6d6", textDecoration: "underline" }}
                  >
                    {label}
                  </a>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
