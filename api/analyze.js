// api/analyze.js

export default async function handler(req, res) {
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Only POST allowed' });
  }

  const { imageBase64 } = req.body;
  if (!imageBase64) {
    return res.status(400).json({ error: 'Missing image data' });
  }

  try {
    const response = await fetch("https://api.openai.com/v1/chat/completions", {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${process.env.OPENAI_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "gpt-4-vision-preview",
        messages: [
          {
            role: "system",
            content: "You're a smart assistant that analyzes movie or show scenes and suggests fashion or furniture items based on it."
          },
          {
            role: "user",
            content: [
              {
                type: "text",
                text: "Analyze this image and suggest possible products (clothes, furniture, accessories) the user could buy similar to those shown."
              },
              {
                type: "image_url",
                image_url: {
                  url: `data:image/jpeg;base64,${imageBase64}`
                }
              }
            ]
          }
        ],
        max_tokens: 500
      }),
    });

    const data = await response.json();
    const message = data.choices?.[0]?.message?.content;

    res.status(200).json({ suggestions: message || "No suggestions returned." });
  } catch (err) {
    console.error("OpenAI API error:", err);
    res.status(500).json({ error: "❌ Error connecting to AI." });
  }
}
