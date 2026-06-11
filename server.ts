import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { db, loadDB } from './server/db.js';
import { fitModel, predictProbabilityRaw, cleanAndSummarize } from './server/ml.js';
import { calculateSHAP, calculateLIME } from './server/explain.js';
import { generateNaturalExplanation, askXAIChatbot } from './server/geminiService.js';
import { createServer as createViteServer } from 'vite';

// Load environmental properties
import dotenv from 'dotenv';
dotenv.config();

// ES module path resolution setup
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  // Load databases
  loadDB();

  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: '10mb' }));

  // ==========================================
  // AUTHENTICATION ENDPOINTS
  // ==========================================
  app.post('/api/auth/register', (req, res) => {
    try {
      const { email, password } = req.body;
      if (!email || !password) {
        return res.status(400).json({ error: 'Email and password are required' });
      }

      const users = db.getUsers();
      if (users.some(u => u.email.toLowerCase() === email.toLowerCase())) {
        return res.status(400).json({ error: 'User already exists with this email' });
      }

      const newUser = {
        id: `u-${Math.random().toString(36).substr(2, 9)}`,
        email: email.toLowerCase(),
        role: 'user' as const,
        createdAt: new Date().toISOString()
      };

      db.addUser(newUser);
      res.status(201).json({ message: 'User registered successfully', user: newUser });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.post('/api/auth/login', (req, res) => {
    try {
      const { email, password } = req.body;
      if (!email || !password) {
        return res.status(400).json({ error: 'Email and password are required' });
      }

      const users = db.getUsers();
      const matched = users.find(u => u.email.toLowerCase() === email.toLowerCase());

      if (!matched) {
        return res.status(401).json({ error: 'Invalid email or password' });
      }

      // Simple session payload (JWT like)
      res.json({
        token: `session-token-${matched.id}`,
        user: matched
      });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ==========================================
  // DATASET MANAGEMENT ENDPOINTS
  // ==========================================
  app.get('/api/datasets', (req, res) => {
    try {
      res.json(db.getDatasets());
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.post('/api/datasets/upload', (req, res) => {
    try {
      const { name, description, rawData, columns, uploadedBy } = req.body;

      if (!name || !description || !rawData || !Array.isArray(rawData) || rawData.length === 0) {
        return res.status(400).json({ error: 'Invalid dataset payload. Must provide name, description, and rawRows.' });
      }

      // Calculate automatic stats for columns
      const sampleRow = rawData[0];
      const parsedColumns = columns || Object.keys(sampleRow).map(key => {
        const firstVal = sampleRow[key];
        const isNumeric = !isNaN(Number(firstVal)) && firstVal !== null && firstVal !== '';
        
        // Compute statistics
        const vals = rawData.map(r => Number(r[key])).filter(v => !isNaN(v));
        const missingCount = rawData.filter(r => r[key] === null || r[key] === undefined || r[key] === '').length;
        
        return {
          name: key,
          type: isNumeric ? 'numeric' as const : 'categorical' as const,
          missingCount,
          mean: isNumeric && vals.length > 0 ? vals.reduce((a, b) => a + b, 0) / vals.length : undefined,
          min: isNumeric && vals.length > 0 ? Math.min(...vals) : undefined,
          max: isNumeric && vals.length > 0 ? Math.max(...vals) : undefined,
        };
      });

      const newDataset = {
        id: `d-${Math.random().toString(36).substr(2, 9)}`,
        name,
        description,
        rowCount: rawData.length,
        colCount: parsedColumns.length,
        columns: parsedColumns,
        rawData,
        createdAt: new Date().toISOString(),
        uploadedBy: uploadedBy || 'user'
      };

      db.addDataset(newDataset);
      res.status(201).json(newDataset);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.post('/api/datasets/:id/clean', (req, res) => {
    try {
      const { id } = req.params;
      const { strategy } = req.body; // 'mean' | 'median' | 'drop'

      const dataset = db.getDatasetById(id);
      if (!dataset) {
        return res.status(404).json({ error: 'Dataset not found' });
      }

      const cleanedDataset = cleanAndSummarize(dataset, strategy || 'mean');
      
      // Replace old dataset with cleaned state
      db.deleteDataset(id);
      db.addDataset(cleanedDataset);

      res.json(cleanedDataset);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.delete('/api/datasets/:id', (req, res) => {
    try {
      db.deleteDataset(req.params.id);
      res.json({ message: 'Dataset and associated models purged successfully.' });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ==========================================
  // MACHINE LEARNING ENGINE
  // ==========================================
  app.get('/api/models', (req, res) => {
    try {
      res.json(db.getModels());
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.post('/api/models/train', (req, res) => {
    try {
      const { datasetId, modelType, targetColumn, selectedFeatures } = req.body;

      if (!datasetId || !modelType || !targetColumn || !selectedFeatures || !Array.isArray(selectedFeatures)) {
        return res.status(400).json({ error: 'Missing parameters. Need datasetId, modelType, targetColumn, and selectedFeatures' });
      }

      const dataset = db.getDatasetById(datasetId);
      if (!dataset) {
        return res.status(404).json({ error: 'Dataset not found' });
      }

      // Fit the model dynamically using our ML module
      const trainedModel = fitModel(dataset, modelType, targetColumn, selectedFeatures);
      
      db.addModel(trainedModel);
      res.json(trainedModel);
    } catch (err: any) {
      console.error('Model training failed:', err);
      res.status(500).json({ error: err.message });
    }
  });

  app.delete('/api/models/:id', (req, res) => {
    try {
      db.deleteModel(req.params.id);
      res.json({ message: 'Model deleted successfully.' });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ==========================================
  // PREDICTION AND EXPLAINABILITY ENDPOINTS
  // ==========================================
  app.get('/api/predictions', (req, res) => {
    try {
      res.json(db.getPredictions());
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.post('/api/predictions/predict', async (req, res) => {
    try {
      const { modelId, inputData } = req.body;

      if (!modelId || !inputData) {
        return res.status(400).json({ error: 'Missing modelId or inputData key-records' });
      }

      const model = db.getModelById(modelId);
      if (!model) {
        return res.status(404).json({ error: 'Trained model not found' });
      }

      // 1. Core Model prediction probability
      const prob = predictProbabilityRaw(inputData, model.selectedFeatures, model.type, model.modelData);
      const predictedClass = prob >= 0.5 ? 1 : 0;

      // 2. Generate local SHAP values
      const shapValues = calculateSHAP(inputData, model);

      // 3. Generate LIME local slopes
      const limeExplainer = calculateLIME(inputData, model);

      // 4. Generate AI summaries
      const naturalExplanation = await generateNaturalExplanation({
        inputData,
        predictionClass: predictedClass,
        predictionProbability: prob,
        shapValues,
        limeExplainer,
        modelName: model.name
      }, model);

      const prediction = {
        id: `p-${Math.random().toString(36).substr(2, 9)}`,
        modelId: model.id,
        modelName: model.name,
        modelType: model.type,
        datasetId: model.datasetId,
        inputData,
        predictionClass: predictedClass,
        predictionProbability: prob,
        shapValues,
        limeExplainer,
        naturalExplanation,
        createdAt: new Date().toISOString()
      };

      db.addPrediction(prediction);
      res.status(201).json(prediction);
    } catch (err: any) {
      console.error('Prediction failed:', err);
      res.status(500).json({ error: err.message });
    }
  });

  // ==========================================
  // PDF REPORT ARCHIVES ENDPOINTS
  // ==========================================
  app.get('/api/predictions/:predictionId/reports', (req, res) => {
    try {
      res.json(db.getReportsByPredictionId(req.params.predictionId));
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.post('/api/predictions/:predictionId/reports', (req, res) => {
    try {
      const { predictionId } = req.params;
      const { title, recommendations, notes } = req.body;

      const prediction = db.getPredictionById(predictionId);
      if (!prediction) {
        return res.status(404).json({ error: 'Prediction target not found' });
      }

      const newReport = {
        id: `r-${Math.random().toString(36).substr(2, 9)}`,
        predictionId,
        title: title || `Explainability Report - Pred#${predictionId.slice(2, 6)}`,
        recommendations: recommendations || ['Review and audit primary features', 'Discuss LIME sensitivity variables with user'],
        notes,
        createdAt: new Date().toISOString()
      };

      db.addReport(newReport);
      res.status(201).json(newReport);
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ==========================================
  // CHATBOT INTERACTION ENDPOINTS
  // ==========================================
  app.get('/api/chat/:userId', (req, res) => {
    try {
      res.json(db.getChatHistory(req.params.userId));
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  app.post('/api/chat', async (req, res) => {
    try {
      const { userId, content, predictionId } = req.body;

      if (!userId || !content) {
        return res.status(400).json({ error: 'Missing userId or content parameters' });
      }

      if (!predictionId) {
        return res.status(400).json({ error: 'Please choose or execute a prediction to provide model context to the Chatbot.' });
      }

      const predictionObj = db.getPredictionById(predictionId);
      if (!predictionObj) {
        return res.status(404).json({ error: 'Selected prediction context does not exist.' });
      }

      const activeModel = db.getModelById(predictionObj.modelId);
      if (!activeModel) {
        return res.status(404).json({ error: 'Trained model associated with prediction could not be located.' });
      }

      // Add user message to state database
      const userMsg = {
        id: `msg-${Math.random().toString(36).substr(2, 9)}`,
        userId,
        role: 'user' as const,
        content,
        predictionId,
        createdAt: new Date().toISOString()
      };
      db.addChatMessage(userMsg);

      // Get historic thread for Gemini chat memory
      const thread = db.getChatHistory(userId).map(msg => ({
        role: msg.role,
        content: msg.content
      }));

      // Call assistant to reply with LLM or fallback
      const assistantText = await askXAIChatbot(content, thread, predictionObj, activeModel);

      const assistantMsg = {
        id: `msg-${Math.random().toString(36).substr(2, 9)}`,
        userId,
        role: 'assistant' as const,
        content: assistantText,
        predictionId,
        createdAt: new Date().toISOString()
      };
      db.addChatMessage(assistantMsg);

      res.status(201).json(assistantMsg);
    } catch (err: any) {
      console.error('Chat routing failed:', err);
      res.status(500).json({ error: err.message });
    }
  });

  app.delete('/api/chat/:userId', (req, res) => {
    try {
      db.clearChatHistory(req.params.userId);
      res.json({ message: 'Conversation cleared.' });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // ==========================================
  // STATIC ASSETS AND SPA RENDERING
  // ==========================================
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server launched and listening on http://localhost:${PORT}`);
  });
}

startServer();
