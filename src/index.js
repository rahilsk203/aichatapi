/**
 * AI Chat API - Cloudflare Workers
 * OpenAI-compatible chat completions endpoint with Google Gemini integration
 * Includes WebSocket support for real-time connections
 */

// Constants
const RATE_LIMIT_WINDOW = 60; // 1 minute
const RATE_LIMIT_REQUESTS = 100; // requests per window
const CACHE_TTL = 300; // 5 minutes

// WebSocket connection storage
const wsConnections = new Map();

// Error responses
const ERROR_RESPONSES = {
  UNAUTHORIZED: { error: { message: "Unauthorized", type: "authentication_error", code: "invalid_api_key" } },
  RATE_LIMITED: { error: { message: "Rate limit exceeded", type: "rate_limit_error", code: "rate_limit_exceeded" } },
  INVALID_REQUEST: { error: { message: "Invalid request", type: "invalid_request_error", code: "invalid_request" } },
  INTERNAL_ERROR: { error: { message: "Internal server error", type: "internal_error", code: "internal_error" } },
  MODEL_NOT_FOUND: { error: { message: "Model not found", type: "invalid_request_error", code: "model_not_found" } }
};

/**
 * Rate limiting utility
 */
class RateLimiter {
  constructor() {
    this.requests = new Map();
  }

  isAllowed(identifier) {
    const now = Date.now();
    const windowStart = now - (RATE_LIMIT_WINDOW * 1000);
    
    if (!this.requests.has(identifier)) {
      this.requests.set(identifier, []);
    }
    
    const userRequests = this.requests.get(identifier);
    const validRequests = userRequests.filter(timestamp => timestamp > windowStart);
    
    if (validRequests.length >= RATE_LIMIT_REQUESTS) {
      return false;
    }
    
    validRequests.push(now);
    this.requests.set(identifier, validRequests);
    return true;
  }
}

const rateLimiter = new RateLimiter();

/**
 * Authentication middleware
 */
function authenticateRequest(request) {
  const authHeader = request.headers.get('Authorization');
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return null;
  }
  
  const apiKey = authHeader.substring(7);
  // In production, validate against stored API keys
  // For now, we'll use a simple check
  return apiKey === 'your-api-key-here' ? apiKey : null;
}

/**
 * Validate request body
 */
function validateRequest(body) {
  if (!body.messages || !Array.isArray(body.messages) || body.messages.length === 0) {
    return { valid: false, error: 'messages array is required and must not be empty' };
  }
  
  for (const message of body.messages) {
    if (!message.role || !message.content) {
      return { valid: false, error: 'each message must have role and content' };
    }
    if (!['system', 'user', 'assistant'].includes(message.role)) {
      return { valid: false, error: 'invalid message role' };
    }
  }
  
  if (body.model && !body.model.startsWith('gemini-')) {
    return { valid: false, error: 'unsupported model' };
  }
  
  return { valid: true };
}

/**
 * Fetch user context from internal API
 */
async function fetchUserContext(userId, env) {
  try {
    const response = await fetch(`${env.INTERNAL_API_URL}/api/user/context`, {
      headers: {
        'Authorization': `Bearer ${env.INTERNAL_API_KEY}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ userId })
    });
    
    if (!response.ok) {
      console.warn('Failed to fetch user context:', response.status);
      return null;
    }
    
    return await response.json();
  } catch (error) {
    console.error('Error fetching user context:', error);
    return null;
  }
}

/**
 * Convert OpenAI format to Gemini format
 */
function convertToGeminiFormat(messages, userContext = null) {
  const geminiMessages = [];
  
  // Add system message if present
  const systemMessage = messages.find(m => m.role === 'system');
  if (systemMessage) {
    geminiMessages.push({
      role: 'user',
      parts: [{ text: systemMessage.content }]
    });
    geminiMessages.push({
      role: 'model',
      parts: [{ text: 'I understand. I will follow these instructions.' }]
    });
  }
  
  // Add user context if available
  if (userContext) {
    geminiMessages.push({
      role: 'user',
      parts: [{ text: `User Context: ${JSON.stringify(userContext)}` }]
    });
    geminiMessages.push({
      role: 'model',
      parts: [{ text: 'I have access to the user context and will use it to provide more relevant responses.' }]
    });
  }
  
  // Convert remaining messages
  for (const message of messages) {
    if (message.role === 'system') continue; // Already handled
    
    geminiMessages.push({
      role: message.role === 'user' ? 'user' : 'model',
      parts: [{ text: message.content }]
    });
  }
  
  return geminiMessages;
}

/**
 * Call Gemini API
 */
async function callGeminiAPI(messages, options, env) {
  try {
    const geminiMessages = convertToGeminiFormat(messages, options.userContext);
    
    const response = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${env.MODEL || 'gemini-2.0-flash-exp'}:generateContent`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${env.GEMINI_API_KEY}`
      },
      body: JSON.stringify({
        contents: geminiMessages,
        generationConfig: {
          maxOutputTokens: parseInt(options.maxTokens || env.MAX_TOKENS || 4096),
          temperature: options.temperature || 0.7,
          topP: options.topP || 0.9,
          topK: options.topK || 40
        },
        safetySettings: [
          {
            category: "HARM_CATEGORY_HARASSMENT",
            threshold: "BLOCK_MEDIUM_AND_ABOVE"
          },
          {
            category: "HARM_CATEGORY_HATE_SPEECH",
            threshold: "BLOCK_MEDIUM_AND_ABOVE"
          },
          {
            category: "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            threshold: "BLOCK_MEDIUM_AND_ABOVE"
          },
          {
            category: "HARM_CATEGORY_DANGEROUS_CONTENT",
            threshold: "BLOCK_MEDIUM_AND_ABOVE"
          }
        ]
      })
    });
    
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      console.error('Gemini API error:', response.status, errorData);
      throw new Error(`Gemini API error: ${response.status}`);
    }
    
    const data = await response.json();
    return data.candidates[0].content.parts[0].text;
  } catch (error) {
    console.error('Error calling Gemini API:', error);
    throw error;
  }
}

/**
 * Generate streaming response
 */
function* generateStreamingResponse(content) {
  const chunks = content.split(' ');
  for (const chunk of chunks) {
    yield `data: ${JSON.stringify({
      id: `chatcmpl-${Date.now()}`,
      object: 'chat.completion.chunk',
      created: Math.floor(Date.now() / 1000),
      model: 'gemini-2.0-flash-exp',
      choices: [{
        index: 0,
        delta: { content: chunk + ' ' },
        finish_reason: null
      }]
    })}\n\n`;
  }
  
  yield `data: ${JSON.stringify({
    id: `chatcmpl-${Date.now()}`,
    object: 'chat.completion.chunk',
    created: Math.floor(Date.now() / 1000),
    model: 'gemini-2.0-flash-exp',
    choices: [{
      index: 0,
      delta: {},
      finish_reason: 'stop'
    }]
  })}\n\n`;
  
  yield 'data: [DONE]\n\n';
}

/**
 * Save chat history to KV
 */
async function saveChatHistory(userId, messages, response, env) {
  if (!env.CHAT_HISTORY) return;
  
  try {
    const historyKey = `chat:${userId}:${Date.now()}`;
    const historyData = {
      messages,
      response,
      timestamp: Date.now()
    };
    
    await env.CHAT_HISTORY.put(historyKey, JSON.stringify(historyData), {
      expirationTtl: 86400 // 24 hours
    });
  } catch (error) {
    console.error('Error saving chat history:', error);
  }
}

/**
 * Handle WebSocket connections
 */
async function handleWebSocket(request, env) {
  const url = new URL(request.url);
  const apiKey = url.searchParams.get('api_key');
  
  // Validate API key
  if (!apiKey || apiKey !== 'your-api-key-here') {
    return new Response('Unauthorized', { status: 401 });
  }
  
  const userId = url.searchParams.get('user_id') || 'anonymous';
  
  // Create WebSocket pair
  const [client, server] = Object.values(new WebSocketPair());
  
  // Store connection
  wsConnections.set(userId, server);
  
  // Handle WebSocket messages
  server.accept();
  
  server.addEventListener('message', async (event) => {
    try {
      const data = JSON.parse(event.data);
      
      if (data.type === 'chat') {
        // Rate limiting for WebSocket
        if (!rateLimiter.isAllowed(userId)) {
          server.send(JSON.stringify({
            type: 'error',
            message: 'Rate limit exceeded'
          }));
          return;
        }
        
        // Process chat message
        const messages = data.messages || [];
        const options = {
          maxTokens: data.max_tokens || 4096,
          temperature: data.temperature || 0.7,
          topP: data.top_p || 0.9,
          topK: data.top_k || 40
        };
        
        // Fetch user context
        let userContext = null;
        if (env.INTERNAL_API_URL && env.INTERNAL_API_KEY) {
          userContext = await fetchUserContext(userId, env);
        }
        
        // Call Gemini API
        const response = await callGeminiAPI(messages, {
          ...options,
          userContext
        });
        
        // Save chat history
        if (env.CHAT_HISTORY) {
          saveChatHistory(userId, messages, response, env);
        }
        
        // Send response
        server.send(JSON.stringify({
          type: 'chat_response',
          id: `chatcmpl-${Date.now()}`,
          created: Math.floor(Date.now() / 1000),
          model: env.MODEL || 'gemini-2.0-flash-exp',
          message: {
            role: 'assistant',
            content: response
          }
        }));
      }
    } catch (error) {
      console.error('WebSocket error:', error);
      server.send(JSON.stringify({
        type: 'error',
        message: 'Internal server error'
      }));
    }
  });
  
  server.addEventListener('close', () => {
    wsConnections.delete(userId);
  });
  
  server.addEventListener('error', () => {
    wsConnections.delete(userId);
  });
  
  // Send connection confirmation
  server.send(JSON.stringify({
    type: 'connected',
    message: 'WebSocket connection established',
    userId: userId
  }));
  
  return new Response(null, { status: 101, webSocket: client });
}

/**
 * Main handler
 */
export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    
    // Handle WebSocket upgrade
    if (url.pathname === '/ws' && request.headers.get('Upgrade') === 'websocket') {
      return handleWebSocket(request, env);
    }
    
    // CORS headers
    const corsHeaders = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization',
      'Access-Control-Max-Age': '86400'
    };
    
    // Handle preflight requests
    if (request.method === 'OPTIONS') {
      return new Response(null, { headers: corsHeaders });
    }
    
    // Only allow POST requests for HTTP API
    if (request.method !== 'POST') {
      return new Response(JSON.stringify(ERROR_RESPONSES.INVALID_REQUEST), {
        status: 405,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' }
      });
    }
    
    // Handle chat completions endpoint
    if (request.url.includes('/v1/chat/completions')) {
      return handleChatCompletions(request, env, ctx, corsHeaders);
    }
    
    // Handle health check
    if (request.url.includes('/health')) {
      return new Response(JSON.stringify({ 
        status: 'healthy', 
        timestamp: Date.now(),
        ws_connections: wsConnections.size
      }), {
        headers: { ...corsHeaders, 'Content-Type': 'application/json' }
      });
    }
    
    // 404 for unknown endpoints
    return new Response(JSON.stringify({ error: 'Not found' }), {
      status: 404,
      headers: { ...corsHeaders, 'Content-Type': 'application/json' }
    });
  }
};

/**
 * Handle chat completions requests
 */
async function handleChatCompletions(request, env, ctx, corsHeaders) {
  try {
    // Authenticate request
    const apiKey = authenticateRequest(request);
    if (!apiKey) {
      return new Response(JSON.stringify(ERROR_RESPONSES.UNAUTHORIZED), {
        status: 401,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' }
      });
    }
    
    // Rate limiting
    const clientId = request.headers.get('X-Client-ID') || request.headers.get('CF-Connecting-IP') || 'unknown';
    if (!rateLimiter.isAllowed(clientId)) {
      return new Response(JSON.stringify(ERROR_RESPONSES.RATE_LIMITED), {
        status: 429,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' }
      });
    }
    
    // Parse request body
    let body;
    try {
      body = await request.json();
    } catch (error) {
      return new Response(JSON.stringify(ERROR_RESPONSES.INVALID_REQUEST), {
        status: 400,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' }
      });
    }
    
    // Validate request
    const validation = validateRequest(body);
    if (!validation.valid) {
      return new Response(JSON.stringify({
        error: { message: validation.error, type: 'invalid_request_error', code: 'invalid_request' }
      }), {
        status: 400,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' }
      });
    }
    
    // Extract user ID from request
    const userId = body.user_id || request.headers.get('X-User-ID') || 'anonymous';
    
    // Fetch user context (non-blocking)
    let userContext = null;
    if (env.INTERNAL_API_URL && env.INTERNAL_API_KEY) {
      ctx.waitUntil(fetchUserContext(userId, env).then(context => {
        userContext = context;
      }));
    }
    
    // Call Gemini API
    const geminiResponse = await callGeminiAPI(body.messages, {
      maxTokens: body.max_tokens,
      temperature: body.temperature,
      topP: body.top_p,
      topK: body.top_k,
      userContext
    });
    
    // Save chat history (non-blocking)
    if (env.CHAT_HISTORY) {
      ctx.waitUntil(saveChatHistory(userId, body.messages, geminiResponse, env));
    }
    
    // Handle streaming
    if (body.stream === true) {
      const stream = new ReadableStream({
        start(controller) {
          const encoder = new TextEncoder();
          
          for (const chunk of generateStreamingResponse(geminiResponse)) {
            controller.enqueue(encoder.encode(chunk));
          }
          controller.close();
        }
      });
      
      return new Response(stream, {
        headers: {
          ...corsHeaders,
          'Content-Type': 'text/plain; charset=utf-8',
          'Cache-Control': 'no-cache',
          'Connection': 'keep-alive'
        }
      });
    }
    
    // Return JSON response
    const response = {
      id: `chatcmpl-${Date.now()}`,
      object: 'chat.completion',
      created: Math.floor(Date.now() / 1000),
      model: body.model || env.MODEL || 'gemini-2.0-flash-exp',
      choices: [{
        index: 0,
        message: {
          role: 'assistant',
          content: geminiResponse
        },
        finish_reason: 'stop'
      }],
      usage: {
        prompt_tokens: body.messages.reduce((sum, m) => sum + m.content.length, 0),
        completion_tokens: geminiResponse.length,
        total_tokens: body.messages.reduce((sum, m) => sum + m.content.length, 0) + geminiResponse.length
      }
    };
    
    return new Response(JSON.stringify(response), {
      headers: { ...corsHeaders, 'Content-Type': 'application/json' }
    });
    
  } catch (error) {
    console.error('Error in chat completions:', error);
    
    return new Response(JSON.stringify(ERROR_RESPONSES.INTERNAL_ERROR), {
      status: 500,
      headers: { ...corsHeaders, 'Content-Type': 'application/json' }
    });
  }
} 