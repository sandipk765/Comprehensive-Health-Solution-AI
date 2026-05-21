"""
BUILT-IN MEDICINE DATABASE — All 41 ML Predicted Diseases
===========================================================
This file contains hardcoded Allopathic + Ayurvedic medicine data
for ALL 41 diseases that the ML model can predict.

This serves as a FALLBACK when the Kaggle datasets are not yet downloaded.
Once you add the Kaggle CSVs, the system auto-upgrades to use those instead.

Structure:
  ALLOPATHIC_DB[disease] = {
      "medicines": [...],
      "dosage": "...",
      "side_effects": [...],
      "doctor_type": "..."
  }

  AYURVEDIC_DB[disease] = {
      "herbs": [...],
      "remedies": [...],
      "yoga": [...],
      "notes": "..."
  }
"""

# ─────────────────────────────────────────────────────────
# ALLOPATHIC DATABASE — 41 ML Diseases
# ─────────────────────────────────────────────────────────
ALLOPATHIC_DB = {

    "fungal infection": {
        "medicines": ["Clotrimazole", "Fluconazole", "Itraconazole", "Terbinafine", "Ketoconazole"],
        "dosage": "Fluconazole 150mg single dose OR Itraconazole 200mg for 7 days",
        "side_effects": ["Nausea", "Abdominal pain", "Liver enzyme elevation", "Skin rash"],
        "doctor_type": "Dermatologist / General Physician"
    },

    "allergy": {
        "medicines": ["Cetirizine", "Loratadine", "Fexofenadine", "Montelukast", "Prednisolone"],
        "dosage": "Cetirizine 10mg once daily OR Loratadine 10mg once daily",
        "side_effects": ["Drowsiness", "Dry mouth", "Headache", "Fatigue"],
        "doctor_type": "Allergist / General Physician"
    },

    "gerd": {
        "medicines": ["Omeprazole", "Pantoprazole", "Ranitidine", "Antacids (Gelusil)", "Domperidone"],
        "dosage": "Omeprazole 20mg before meals for 4–8 weeks",
        "side_effects": ["Headache", "Diarrhea", "Vitamin B12 deficiency (long-term)", "Nausea"],
        "doctor_type": "Gastroenterologist"
    },

    "chronic cholestasis": {
        "medicines": ["Ursodeoxycholic acid (UDCA)", "Cholestyramine", "Rifampicin", "Vitamin K"],
        "dosage": "UDCA 13–15 mg/kg/day in divided doses",
        "side_effects": ["Diarrhea", "Nausea", "Hair loss", "Back pain"],
        "doctor_type": "Hepatologist / Gastroenterologist"
    },

    "drug reaction": {
        "medicines": ["Stop causative drug", "Antihistamines (Diphenhydramine)", "Corticosteroids", "Epinephrine (severe)"],
        "dosage": "Diphenhydramine 25–50mg every 6 hours for mild reactions",
        "side_effects": ["Depends on treatment used"],
        "doctor_type": "Emergency Physician / Dermatologist"
    },

    "peptic ulcer diseae": {
        "medicines": ["Omeprazole", "Amoxicillin", "Clarithromycin", "Metronidazole", "Antacids"],
        "dosage": "Triple therapy: Omeprazole 20mg + Amoxicillin 1g + Clarithromycin 500mg twice daily for 14 days",
        "side_effects": ["Metallic taste", "Nausea", "Diarrhea", "Abdominal discomfort"],
        "doctor_type": "Gastroenterologist"
    },

    "aids": {
        "medicines": ["Antiretroviral Therapy (ART)", "Tenofovir", "Emtricitabine", "Efavirenz", "Lopinavir/Ritonavir"],
        "dosage": "Lifelong ART — specific regimen prescribed by HIV specialist",
        "side_effects": ["Nausea", "Fatigue", "Lipodystrophy", "Neuropathy", "Liver toxicity"],
        "doctor_type": "Infectious Disease Specialist / HIV Specialist"
    },

    "diabetes": {
        "medicines": ["Metformin", "Glipizide", "Insulin (Type 1)", "Sitagliptin", "Empagliflozin"],
        "dosage": "Metformin 500mg twice daily with meals (initial dose)",
        "side_effects": ["GI upset", "Lactic acidosis (rare)", "Hypoglycemia", "Weight gain"],
        "doctor_type": "Endocrinologist / Diabetologist"
    },

    "gastroenteritis": {
        "medicines": ["ORS (Oral Rehydration Salts)", "Zinc supplements", "Ondansetron", "Metronidazole", "Ciprofloxacin"],
        "dosage": "ORS: 200–400ml after each loose stool. Zinc 20mg/day for 10–14 days",
        "side_effects": ["Nausea (Metronidazole)", "QT prolongation (Ondansetron)"],
        "doctor_type": "General Physician / Gastroenterologist"
    },

    "bronchial asthma": {
        "medicines": ["Salbutamol inhaler", "Budesonide inhaler", "Montelukast", "Ipratropium", "Prednisolone"],
        "dosage": "Salbutamol 100–200mcg as needed. Budesonide 200–400mcg twice daily",
        "side_effects": ["Tremor", "Palpitations", "Oral thrush (inhaler)", "Hoarseness"],
        "doctor_type": "Pulmonologist / Allergist"
    },

    "hypertension": {
        "medicines": ["Amlodipine", "Losartan", "Atenolol", "Hydrochlorothiazide", "Ramipril"],
        "dosage": "Amlodipine 5mg once daily (initial). Losartan 50mg once daily",
        "side_effects": ["Ankle swelling (Amlodipine)", "Dry cough (ACE inhibitors)", "Dizziness", "Fatigue"],
        "doctor_type": "Cardiologist / General Physician"
    },

    "migraine": {
        "medicines": ["Sumatriptan", "Ibuprofen", "Paracetamol", "Propranolol (prevention)", "Topiramate"],
        "dosage": "Sumatriptan 50–100mg at onset of migraine. Ibuprofen 400–600mg",
        "side_effects": ["Chest tightness (Sumatriptan)", "GI bleeding (NSAIDs)", "Fatigue", "Tingling"],
        "doctor_type": "Neurologist"
    },

    "cervical spondylosis": {
        "medicines": ["Ibuprofen", "Diclofenac", "Muscle relaxants (Methocarbamol)", "Gabapentin", "Methylcobalamin"],
        "dosage": "Ibuprofen 400–600mg 3 times daily with food",
        "side_effects": ["GI upset", "Drowsiness (muscle relaxants)", "Kidney stress (NSAIDs)"],
        "doctor_type": "Orthopedist / Neurologist"
    },

    "jaundice": {
        "medicines": ["Ursodeoxycholic acid", "Silymarin", "Vitamin K", "IV fluids", "Phenobarbital (neonatal)"],
        "dosage": "Treat underlying cause — Silymarin 140mg 3 times daily",
        "side_effects": ["Diarrhea", "Nausea"],
        "doctor_type": "Hepatologist / Gastroenterologist"
    },

    "malaria": {
        "medicines": ["Chloroquine", "Artemether-Lumefantrine (Coartem)", "Primaquine", "Doxycycline", "Quinine"],
        "dosage": "Artemether-Lumefantrine: 4 tablets at 0, 8, 24, 36, 48, 60 hours",
        "side_effects": ["Nausea", "Vomiting", "Dizziness", "QT prolongation", "Hemolysis (Primaquine)"],
        "doctor_type": "Infectious Disease Specialist / General Physician"
    },

    "chicken pox": {
        "medicines": ["Acyclovir", "Calamine lotion", "Antihistamines (Chlorpheniramine)", "Paracetamol"],
        "dosage": "Acyclovir 800mg 5 times daily for 7 days (adults)",
        "side_effects": ["Nausea", "Headache", "Renal impairment (high dose)"],
        "doctor_type": "General Physician / Dermatologist"
    },

    "dengue": {
        "medicines": ["Paracetamol (only)", "IV fluids", "Platelet transfusion (severe)", "ORS"],
        "dosage": "Paracetamol 500–1000mg every 6 hours. AVOID Aspirin/Ibuprofen",
        "side_effects": ["Hepatotoxicity (high-dose paracetamol)"],
        "doctor_type": "General Physician / Infectious Disease"
    },

    "typhoid": {
        "medicines": ["Ciprofloxacin", "Azithromycin", "Ceftriaxone", "Chloramphenicol"],
        "dosage": "Ciprofloxacin 500mg twice daily for 10–14 days",
        "side_effects": ["Nausea", "Diarrhea", "Tendon rupture risk (Cipro)", "GI upset"],
        "doctor_type": "General Physician / Infectious Disease"
    },

    "hepatitis a": {
        "medicines": ["Supportive care", "IV fluids", "Antiemetics", "Rest", "Avoid hepatotoxic drugs"],
        "dosage": "No specific antiviral — supportive treatment only",
        "side_effects": ["N/A — treatment is supportive"],
        "doctor_type": "Hepatologist / Gastroenterologist"
    },

    "hepatitis b": {
        "medicines": ["Tenofovir", "Entecavir", "Lamivudine", "Interferon alfa", "Adefovir"],
        "dosage": "Tenofovir 300mg once daily (long-term) OR Entecavir 0.5mg once daily",
        "side_effects": ["Renal toxicity (Tenofovir)", "Lactic acidosis", "Headache", "Fatigue"],
        "doctor_type": "Hepatologist"
    },

    "hepatitis c": {
        "medicines": ["Sofosbuvir + Velpatasvir", "Glecaprevir + Pibrentasvir", "Ledipasvir", "Ribavirin"],
        "dosage": "Sofosbuvir/Velpatasvir 400mg/100mg once daily for 12 weeks",
        "side_effects": ["Fatigue", "Headache", "Nausea", "Anemia (Ribavirin)"],
        "doctor_type": "Hepatologist / Gastroenterologist"
    },

    "hepatitis d": {
        "medicines": ["Interferon alfa", "Pegylated interferon", "HBV treatment (co-infection)"],
        "dosage": "Peg-interferon alfa: 180mcg weekly for 48 weeks",
        "side_effects": ["Flu-like symptoms", "Depression", "Thyroid dysfunction", "Neutropenia"],
        "doctor_type": "Hepatologist"
    },

    "hepatitis e": {
        "medicines": ["Supportive care", "Ribavirin (chronic/immunocompromised)", "IV fluids"],
        "dosage": "Ribavirin 600–1000mg/day for 3 months (immunocompromised only)",
        "side_effects": ["Anemia", "Teratogenic (Ribavirin)", "Nausea"],
        "doctor_type": "Hepatologist / General Physician"
    },

    "alcoholic hepatitis": {
        "medicines": ["Prednisolone", "Pentoxifylline", "Thiamine (Vitamin B1)", "Folic acid", "Abstinence"],
        "dosage": "Prednisolone 40mg/day for 28 days",
        "side_effects": ["Immunosuppression", "Hyperglycemia", "GI bleeding risk"],
        "doctor_type": "Hepatologist / Addiction Specialist"
    },

    "tuberculosis": {
        "medicines": ["Isoniazid", "Rifampicin", "Pyrazinamide", "Ethambutol", "Streptomycin"],
        "dosage": "DOTS therapy: HRZE for 2 months, then HR for 4 months (6-month total)",
        "side_effects": ["Hepatotoxicity", "Peripheral neuropathy", "Orange urine (Rifampicin)", "Visual changes"],
        "doctor_type": "Pulmonologist / Chest Physician"
    },

    "common cold": {
        "medicines": ["Paracetamol", "Pseudoephedrine", "Loratadine", "Saline nasal spray", "Zinc lozenges"],
        "dosage": "Paracetamol 500mg every 6 hours as needed",
        "side_effects": ["Drowsiness (antihistamines)", "Elevated BP (decongestants)"],
        "doctor_type": "General Physician"
    },

    "pneumonia": {
        "medicines": ["Amoxicillin-Clavulanate", "Azithromycin", "Levofloxacin", "Ceftriaxone (severe)", "Oxygen therapy"],
        "dosage": "Amoxicillin-Clavulanate 625mg 3 times daily for 7 days",
        "side_effects": ["Diarrhea", "Nausea", "Allergic reactions", "GI upset"],
        "doctor_type": "Pulmonologist / General Physician"
    },

    "dimorphic hemmorhoids(piles)": {
        "medicines": ["Sitz baths", "Hydrocortisone cream", "Fiber supplements", "Laxatives", "Surgical (hemorrhoidectomy)"],
        "dosage": "Hydrocortisone cream 1% applied 3–4 times daily for 7 days",
        "side_effects": ["Skin thinning (long-term steroids)", "GI discomfort (laxatives)"],
        "doctor_type": "Proctologist / General Surgeon"
    },

    "heart attack": {
        "medicines": ["Aspirin", "Clopidogrel", "Streptokinase (thrombolysis)", "Heparin", "Beta-blockers"],
        "dosage": "Aspirin 300mg immediately. Clopidogrel 300mg loading dose",
        "side_effects": ["GI bleeding (Aspirin)", "Bleeding risk", "Arrhythmia"],
        "doctor_type": "Cardiologist — EMERGENCY"
    },

    "varicose veins": {
        "medicines": ["Compression stockings", "Diosmin", "Hesperidin", "Sclerotherapy", "Laser treatment"],
        "dosage": "Diosmin 500mg twice daily. Compression Class II stockings daily",
        "side_effects": ["GI discomfort (Diosmin)", "Skin discoloration (sclerotherapy)"],
        "doctor_type": "Vascular Surgeon / Phlebologist"
    },

    "hypothyroidism": {
        "medicines": ["Levothyroxine (T4)", "Liothyronine (T3)", "Natural desiccated thyroid"],
        "dosage": "Levothyroxine 25–50mcg/day initially, adjusted based on TSH levels",
        "side_effects": ["Palpitations (over-replacement)", "Bone loss", "Insomnia", "Weight loss"],
        "doctor_type": "Endocrinologist"
    },

    "hyperthyroidism": {
        "medicines": ["Methimazole", "Propylthiouracil (PTU)", "Propranolol", "Radioactive Iodine", "Surgery"],
        "dosage": "Methimazole 10–30mg/day in divided doses",
        "side_effects": ["Agranulocytosis (rare)", "Liver toxicity (PTU)", "Rash", "Fever"],
        "doctor_type": "Endocrinologist"
    },

    "hypoglycemia": {
        "medicines": ["Glucose tablets", "Glucagon injection", "Dextrose IV", "Orange juice (15g carbs)"],
        "dosage": "Immediate: 15g fast-acting glucose. Recheck in 15 minutes",
        "side_effects": ["Rebound hyperglycemia", "Nausea (Glucagon)"],
        "doctor_type": "Endocrinologist / Emergency Physician"
    },

    "osteoarthristis": {
        "medicines": ["Paracetamol", "Ibuprofen", "Diclofenac gel", "Glucosamine", "Intra-articular corticosteroids"],
        "dosage": "Paracetamol 1g 3–4 times daily. Ibuprofen 400mg 3 times daily with food",
        "side_effects": ["GI bleeding (NSAIDs)", "Kidney stress", "Liver stress (Paracetamol)"],
        "doctor_type": "Orthopedist / Rheumatologist"
    },

    "arthritis": {
        "medicines": ["Methotrexate", "Hydroxychloroquine", "Sulfasalazine", "Ibuprofen", "Prednisolone"],
        "dosage": "Methotrexate 7.5–25mg weekly with Folic acid 5mg daily",
        "side_effects": ["Liver toxicity", "Bone marrow suppression", "Nausea", "Mouth sores"],
        "doctor_type": "Rheumatologist"
    },

    "urinary tract infection": {
        "medicines": ["Nitrofurantoin", "Ciprofloxacin", "Trimethoprim-Sulfamethoxazole", "Fosfomycin"],
        "dosage": "Nitrofurantoin 100mg twice daily for 5 days (uncomplicated UTI)",
        "side_effects": ["Nausea", "Pulmonary toxicity (long-term Nitrofurantoin)", "GI upset"],
        "doctor_type": "Urologist / General Physician"
    },

    "psoriasis": {
        "medicines": ["Methotrexate", "Ciclosporin", "Topical corticosteroids", "Acitretin", "Biologics (Adalimumab)"],
        "dosage": "Methotrexate 7.5–25mg weekly. Topical corticosteroids applied once/twice daily",
        "side_effects": ["Liver fibrosis (Methotrexate)", "Nephrotoxicity (Ciclosporin)", "Skin thinning"],
        "doctor_type": "Dermatologist"
    },

    "impetigo": {
        "medicines": ["Mupirocin cream (topical)", "Fusidic acid cream", "Flucloxacillin (oral)", "Cephalexin"],
        "dosage": "Mupirocin cream 3 times daily for 5–7 days. Flucloxacillin 250–500mg 4 times daily",
        "side_effects": ["Local irritation", "GI upset (oral antibiotics)", "Allergic reactions"],
        "doctor_type": "Dermatologist / General Physician"
    },

    "acne": {
        "medicines": ["Benzoyl peroxide", "Clindamycin (topical)", "Isotretinoin", "Doxycycline", "Salicylic acid"],
        "dosage": "Benzoyl peroxide 2.5–5% gel once/twice daily. Doxycycline 100mg once daily for 3 months",
        "side_effects": ["Dryness (Benzoyl peroxide)", "Teratogenic (Isotretinoin)", "Photosensitivity"],
        "doctor_type": "Dermatologist"
    },

    "paralysis (brain hemorrhage)": {
        "medicines": ["Mannitol (reduce pressure)", "Nimodipine", "Antiepileptics", "Physiotherapy", "Aspirin (ischemic)"],
        "dosage": "Acute management in ICU — specialist prescribed",
        "side_effects": ["Electrolyte imbalance (Mannitol)", "Hypotension", "Seizures"],
        "doctor_type": "Neurologist / Neurosurgeon — EMERGENCY"
    },

    "(vertigo) paroymsal  positional vertigo": {
        "medicines": ["Epley maneuver (physical)", "Betahistine", "Meclizine", "Diazepam", "Prochlorperazine"],
        "dosage": "Betahistine 8–16mg 3 times daily. Meclizine 12.5–25mg 3 times daily",
        "side_effects": ["Drowsiness", "Dry mouth", "Nausea", "Blurred vision"],
        "doctor_type": "ENT Specialist / Neurologist"
    },

    "migraine": {
        "medicines": ["Sumatriptan", "Rizatriptan", "Ibuprofen", "Propranolol (prevention)", "Amitriptyline"],
        "dosage": "Sumatriptan 50–100mg at onset. Propranolol 40–80mg twice daily (prevention)",
        "side_effects": ["Chest tightness", "Drowsiness", "GI upset", "Cold extremities"],
        "doctor_type": "Neurologist"
    },
}

# ─────────────────────────────────────────────────────────
# AYURVEDIC DATABASE — 41 ML Diseases
# ─────────────────────────────────────────────────────────
AYURVEDIC_DB = {

    "fungal infection": {
        "herbs": ["Neem (Azadirachta indica)", "Turmeric (Curcuma longa)", "Tea Tree Oil", "Garlic (Allium sativum)"],
        "remedies": ["Apply neem paste on affected area", "Turmeric + coconut oil topical application", "Garlic clove direct application", "Neem leaf bath twice daily"],
        "yoga": ["Pranayama for immunity boost", "Surya Namaskar", "Kapalbhati"],
        "notes": "Keep skin dry. Avoid tight clothing. Neem is a proven antifungal in Ayurveda."
    },

    "allergy": {
        "herbs": ["Tulsi (Holy Basil)", "Turmeric", "Haritaki", "Shirish (Albizzia lebbeck)", "Neem"],
        "remedies": ["Tulsi + honey decoction twice daily", "Turmeric milk (Haldi doodh) at night", "Nasal irrigation with saline + turmeric", "Chyawanprash daily"],
        "yoga": ["Anulom Vilom (Alternate nostril breathing)", "Bhramari Pranayama", "Jal Neti"],
        "notes": "Shirish is the most referenced anti-allergic herb in Charaka Samhita."
    },

    "gerd": {
        "herbs": ["Mulethi (Licorice root)", "Amalaki (Amla)", "Shatavari", "Yashtimadhu", "Fennel seeds"],
        "remedies": ["Amla juice before meals", "Mulethi root tea after meals", "Fennel seed + warm water after eating", "Avoid spicy, sour, fried foods"],
        "yoga": ["Vajrasana after meals", "Pawanmuktasana", "Avoid lying down 2 hours after eating"],
        "notes": "Mulethi (Glycyrrhiza glabra) heals GI mucosa. Avoid on high BP."
    },

    "diabetes": {
        "herbs": ["Bitter gourd (Karela)", "Fenugreek (Methi)", "Guduchi (Giloy)", "Vijaysar", "Jamun seeds"],
        "remedies": ["Karela juice 30ml every morning", "Methi seeds soaked overnight — drink water + eat seeds", "Jamun seed powder with water", "Vijaysar wood glass water"],
        "yoga": ["Mandukasana", "Ardha Matsyendrasana", "Pranayama", "Surya Namaskar 12 rounds daily"],
        "notes": "Fenugreek lowers fasting blood sugar. Combine with dietary changes."
    },

    "hypertension": {
        "herbs": ["Ashwagandha", "Arjuna bark", "Sarpagandha (Rauvolfia)", "Brahmi", "Garlic"],
        "remedies": ["Arjuna bark decoction twice daily", "Garlic 2 cloves raw every morning", "Brahmi tea to reduce stress", "Sarpagandha tablet (only under Vaidya supervision)"],
        "yoga": ["Shavasana", "Anulom Vilom", "Bhramari", "Slow walking 30 min daily"],
        "notes": "Sarpagandha is powerful — use only under guidance. Arjuna is a cardiac tonic."
    },

    "malaria": {
        "herbs": ["Neem", "Giloy (Guduchi)", "Chirayata (Swertia chirata)", "Kutki", "Papaya leaf"],
        "remedies": ["Giloy kadha (decoction) twice daily", "Papaya leaf juice 30ml twice daily", "Chirayata decoction (bitter tonic)", "Neem leaf decoction"],
        "yoga": ["Gentle Pranayama", "Rest — avoid strenuous yoga during acute phase"],
        "notes": "Giloy is specifically mentioned in Ayurveda for febrile illnesses. Papaya leaf raises platelet count."
    },

    "dengue": {
        "herbs": ["Papaya leaf (Carica papaya)", "Giloy (Guduchi)", "Neem", "Tulsi"],
        "remedies": ["Papaya leaf juice 30ml twice daily — proven to raise platelets", "Giloy + Papaya leaf combined juice", "Tulsi + black pepper + ginger tea", "Increase fluid intake with coconut water"],
        "yoga": ["Complete rest. Avoid any exercise during acute phase"],
        "notes": "Papaya leaf extract has clinical evidence for raising platelet count in dengue."
    },

    "typhoid": {
        "herbs": ["Triphala", "Guduchi (Giloy)", "Kutki", "Bhumi Amla", "Garlic"],
        "remedies": ["Giloy decoction 30ml twice daily", "Garlic + turmeric in food", "Triphala at bedtime", "Light diet — moong dal, rice, buttermilk"],
        "yoga": ["Rest during acute phase. Pranayama for recovery"],
        "notes": "Easy digestion diet essential. Guduchi is antipyretic and immunomodulatory."
    },

    "tuberculosis": {
        "herbs": ["Vasaka (Adhatoda vasica)", "Pippali (Long pepper)", "Ashwagandha", "Tulsi", "Chyawanprash"],
        "remedies": ["Vasaka leaf juice for respiratory support", "Pippali + honey for cough", "Ashwagandha to rebuild strength post-treatment", "Chyawanprash daily for immunity"],
        "yoga": ["Anulom Vilom", "Pranayama (after starting DOTS treatment)", "Surya Namaskar for immunity"],
        "notes": "Ayurvedic treatment is SUPPORTIVE only — DOTS (allopathic) is mandatory. Never replace."
    },

    "hepatitis a": {
        "herbs": ["Bhumi Amla (Phyllanthus niruri)", "Katuki (Picrorhiza kurroa)", "Kalmegh (Andrographis)", "Punarnava", "Triphala"],
        "remedies": ["Bhumi Amla juice 20ml twice daily", "Kutki powder with honey", "Punarnava decoction", "Avoid all alcohol, oily, heavy food"],
        "yoga": ["Rest. Gentle Pranayama only"],
        "notes": "Bhumi Amla is well-studied for hepatoprotective activity. Kutki is antiviral."
    },

    "hepatitis b": {
        "herbs": ["Bhumi Amla", "Kalmegh", "Katuki", "Arogyavardhini vati", "Kumari (Aloe vera)"],
        "remedies": ["Bhumi Amla 20ml juice twice daily", "Arogyavardhini vati under Vaidya supervision", "Aloe vera gel 20ml + water morning"],
        "yoga": ["Avoid strenuous yoga. Gentle breathing exercises only"],
        "notes": "Bhumi Amla has shown HBsAg negativisation in some studies. Combined with antiviral treatment."
    },

    "hepatitis c": {
        "herbs": ["Bhumi Amla", "Milk Thistle (Silymarin)", "Kutki", "Turmeric"],
        "remedies": ["Milk thistle (Silymarin) 140mg 3 times daily", "Bhumi Amla decoction", "Turmeric + black pepper daily"],
        "yoga": ["Gentle yoga and Pranayama"],
        "notes": "Always combine with antiviral therapy. Silymarin is hepatoprotective."
    },

    "hepatitis d": {
        "herbs": ["Bhumi Amla", "Kutki", "Kalmegh", "Punarnava"],
        "remedies": ["Hepatoprotective herbs as support", "Complete rest and dietary discipline"],
        "yoga": ["Minimal activity — rest focused"],
        "notes": "HDV occurs only with HBV co-infection. Ayurvedic support for liver protection."
    },

    "hepatitis e": {
        "herbs": ["Bhumi Amla", "Kutki", "Punarnava", "Triphala"],
        "remedies": ["Bhumi Amla juice twice daily", "Light diet with no oil/spice", "Punarnava decoction"],
        "yoga": ["Rest. Avoid exertion"],
        "notes": "Self-limiting in most cases. Dangerous in pregnancy — strict medical supervision."
    },

    "alcoholic hepatitis": {
        "herbs": ["Bhumi Amla", "Kutki", "Arogyavardhini", "Bhumyamalaki", "Milk thistle"],
        "remedies": ["Complete alcohol cessation (most important)", "Bhumi Amla + Kutki decoction", "Light easy-to-digest food only"],
        "yoga": ["Yoga Nidra for de-addiction support", "Pranayama"],
        "notes": "Alcohol cessation is THE most important treatment. Ayurveda supports liver regeneration."
    },

    "aids": {
        "herbs": ["Ashwagandha", "Giloy", "Tulsi", "Amalaki (Amla)", "Shatavari"],
        "remedies": ["Chyawanprash daily for immunity", "Giloy + Amla + Ashwagandha combination", "Tulsi tea daily"],
        "yoga": ["Gentle yoga for immunity", "Pranayama daily", "Avoid exhausting practice"],
        "notes": "Ayurveda is SUPPORTIVE ONLY — ART therapy is mandatory and life-saving."
    },

    "bronchial asthma": {
        "herbs": ["Vasaka (Adhatoda vasica)", "Pippali", "Kantakari", "Shirisha", "Pushkarmool"],
        "remedies": ["Vasaka leaf juice with honey", "Sitopaladi churna (classical formulation)", "Steam inhalation with eucalyptus/ajwain", "Avoid cold, dust, smoke triggers"],
        "yoga": ["Anulom Vilom", "Bhramari", "Avoid Kumbhaka (breath retention)"],
        "notes": "Never stop inhalers without doctor advice. Ayurveda manages mild/moderate asthma."
    },

    "urinary tract infection": {
        "herbs": ["Punarnava", "Gokshura (Tribulus)", "Chandraprabha vati", "Coriander seeds", "Chibhitaki"],
        "remedies": ["Gokshura decoction twice daily", "Coriander seed water (soak overnight)", "Chandraprabha vati under guidance", "Increase water intake to 3L/day", "Cranberry juice"],
        "yoga": ["Baddha Konasana", "Malasana", "Vajrasana"],
        "notes": "Gokshura is a urinary antiseptic and diuretic. Avoid spicy/sour food."
    },

    "acne": {
        "herbs": ["Neem", "Turmeric", "Manjistha", "Haridra", "Aloe vera", "Rose water"],
        "remedies": ["Neem paste face mask", "Turmeric + honey mask", "Manjistha powder in warm water (blood purifier)", "Aloe vera gel topical", "Avoid oily, fried food"],
        "yoga": ["Kapalbhati", "Anulom Vilom", "Surya Namaskar — sweat cleanses pores"],
        "notes": "Manjistha purifies blood (Rakta dhatu shodhana). Internal + external approach needed."
    },

    "psoriasis": {
        "herbs": ["Neem", "Turmeric", "Manjistha", "Bakuchi (Psoralea)", "Khadira"],
        "remedies": ["Neem oil topical application", "Bakuchi oil (traditional Ayurvedic)", "Panchakarma — Vamana + Virechana (under Vaidya)", "Manjistha + Triphala decoction"],
        "yoga": ["Kapalbhati (but gentle)", "Sheetali Pranayama (cooling)", "Stress-reduction yoga — major trigger"],
        "notes": "Ayurveda treats psoriasis as Kitibha Kushtha. Panchakarma shows results in chronic cases."
    },

    "impetigo": {
        "herbs": ["Neem", "Turmeric", "Haridra (raw)", "Tea tree oil", "Karanja oil"],
        "remedies": ["Neem + turmeric paste on lesions", "Karanja (Pongamia) oil topical", "Keep area clean and dry", "Triphala decoction oral"],
        "yoga": ["No specific yoga — hygiene and immunity boost"],
        "notes": "Topical neem and turmeric have antibacterial properties against Staph aureus."
    },

    "chicken pox": {
        "herbs": ["Neem", "Turmeric", "Guduchi (Giloy)", "Amla", "Haridra"],
        "remedies": ["Neem leaf bath daily (prevents secondary infection)", "Neem leaf paste on pox", "Giloy + Amla juice for fever", "Light khichdi diet", "Avoid scratching"],
        "yoga": ["Complete rest. Avoid yoga during active infection"],
        "notes": "Neem bath is traditional remedy. Prevents itching and secondary bacterial infection."
    },

    "common cold": {
        "herbs": ["Tulsi", "Ginger (Adrak)", "Black pepper (Kali mirch)", "Honey", "Mulethi"],
        "remedies": ["Tulsi + ginger + black pepper + honey tea", "Steam inhalation with ajwain", "Mulethi root tea for sore throat", "Turmeric + warm milk at night", "Sitopaladi churna"],
        "yoga": ["Jal Neti (saline nasal wash)", "Kapalbhati (mild)", "Pranayama"],
        "notes": "Tulsi kadha is THE most effective traditional Indian cold remedy. Works well in early stages."
    },

    "pneumonia": {
        "herbs": ["Vasaka", "Pippali", "Shunthi (dry ginger)", "Tulsi", "Giloy"],
        "remedies": ["Vasaka + tulsi decoction for respiratory support", "Steam inhalation twice daily", "Giloy for fever management"],
        "yoga": ["Avoid yoga during active infection. Post-recovery: Pranayama for lung strength"],
        "notes": "Ayurveda is SUPPORTIVE only. Antibiotics are mandatory for bacterial pneumonia."
    },

    "heart attack": {
        "herbs": ["Arjuna bark (Terminalia arjuna)", "Ashwagandha", "Sarpagandha", "Guggulu", "Garlic"],
        "remedies": ["Arjuna bark decoction as PREVENTIVE cardiac tonic", "Garlic 2 cloves daily (preventive)", "Hridayarnava Rasa (under Vaidya)"],
        "yoga": ["AVOID yoga during acute attack — CALL EMERGENCY", "Post-recovery: Yoga Nidra, Savasana, Pranayama"],
        "notes": "Arjuna is India's traditional cardiac tonic (Cardiaca). Preventive and post-MI rehabilitation."
    },

    "tuberculosis": {
        "herbs": ["Vasaka", "Pippali", "Ashwagandha", "Chyawanprash", "Vasa"],
        "remedies": ["Vasaka decoction for respiratory symptoms", "Chyawanprash for immunity and recovery"],
        "yoga": ["Pranayama post-DOTS completion", "Anulom Vilom"],
        "notes": "DOTS treatment is mandatory. Ayurveda only as complementary support."
    },

    "migraine": {
        "herbs": ["Brahmi", "Ashwagandha", "Sarpagandha", "Jatamansi", "Shankhapushpi"],
        "remedies": ["Brahmi ghrita nasya (nasal drops)", "Jatamansi + Ashwagandha decoction", "Cold compress + Savasana", "Reduce screen time, irregular sleep is a major trigger"],
        "yoga": ["Yoga Nidra", "Shavasana during attack", "Anulom Vilom (preventive)", "Avoid inversions during headache"],
        "notes": "Jatamansi is a powerful nervine tonic. Nasya (nasal oil drops) is classical treatment for Shiroroga."
    },

    "cervical spondylosis": {
        "herbs": ["Shallaki (Boswellia)", "Ashwagandha", "Guggulu", "Dashamula", "Nirgundi"],
        "remedies": ["Mahanarayana oil local massage (warm)", "Shallaki tablet 400mg twice daily", "Dashamul decoction", "Avoid neck strain, mobile phone use"],
        "yoga": ["Bhujangasana", "Matsyasana", "Neck rotation exercises", "Marjaryasana (cat stretch)"],
        "notes": "Shallaki (Boswellia serrata) has anti-inflammatory evidence. Mahanarayana oil massage very effective."
    },

    "jaundice": {
        "herbs": ["Bhumi Amla", "Kutki", "Punarnava", "Kalmegh", "Kasni (Chicory)"],
        "remedies": ["Bhumi Amla juice 30ml twice daily", "Kutki powder with honey", "Sugarcane + lime juice (liver support)", "No oil, no spices, complete rest", "Punarnava decoction"],
        "yoga": ["Avoid Pranayama during acute phase", "Gentle walking post-recovery"],
        "notes": "Bhumi Amla is the most studied herb for liver disease in Ayurveda."
    },

    "varicose veins": {
        "herbs": ["Horse chestnut (Aesculus)", "Guggulu", "Sariva", "Triphala", "Manjistha"],
        "remedies": ["Leg elevation 30 min, 3 times daily", "Sariva + Manjistha decoction (blood purifier)", "Horse chestnut extract topical gel", "Cold water splash on legs"],
        "yoga": ["Legs-up-the-wall (Viparita Karani)", "Sarvangasana", "Cycling in air", "Avoid prolonged standing"],
        "notes": "Viparita Karani Asana directly helps venous return. Most effective yoga for varicose veins."
    },

    "hypothyroidism": {
        "herbs": ["Kanchanar Guggulu", "Ashwagandha", "Brahmi", "Guggulu", "Punarnava"],
        "remedies": ["Kanchanar Guggulu (classical formulation) under Vaidya", "Ashwagandha 500mg twice daily", "Avoid excess raw cruciferous vegetables (goitrogens)"],
        "yoga": ["Sarvangasana", "Halasana", "Matsyasana (thyroid stimulating)"],
        "notes": "Kanchanar Guggulu is the standard Ayurvedic treatment for thyroid conditions."
    },

    "hyperthyroidism": {
        "herbs": ["Brahmi", "Ashwagandha", "Sarpagandha", "Jatamansi", "Kanchanar Guggulu"],
        "remedies": ["Brahmi + Sarpagandha to calm Vata-Pitta", "Cooling diet (cucumber, coconut, coriander)", "Avoid stimulants, caffeine, excess iodine"],
        "yoga": ["Shavasana", "Yoga Nidra", "Seetali Pranayama (cooling breath)"],
        "notes": "Opposite to hypothyroidism — cooling and calming approach. Avoid Kapalbhati."
    },

    "hypoglycemia": {
        "herbs": ["Vijaysar", "Guduchi", "Amalaki (Amla)", "Shatavari"],
        "remedies": ["Immediate: Glucose/jaggery/fruit juice", "Shatavari for adrenal support", "Regular meal timings (most important)"],
        "yoga": ["Regular light yoga to stabilise metabolism", "Avoid intense yoga on empty stomach"],
        "notes": "Immediate treatment with sugar is essential. Ayurveda helps with long-term blood sugar regulation."
    },

    "osteoarthristis": {
        "herbs": ["Shallaki (Boswellia)", "Guggulu (Commiphora)", "Ashwagandha", "Nirgundi", "Rasna"],
        "remedies": ["Mahanarayana oil warm massage daily", "Shallaki 400mg twice daily", "Castor oil at night (anti-inflammatory)", "Rasnasaptaka kadha (classical)"],
        "yoga": ["Pawanmuktasana series", "Trikonasana", "Virabhadrasana (strengthens joint muscles)", "Avoid high-impact exercise"],
        "notes": "Shallaki has strong clinical evidence for osteoarthritis. Reduces knee pain and improves mobility."
    },

    "arthritis": {
        "herbs": ["Shallaki", "Guggulu", "Ashwagandha", "Nirgundi", "Rasna", "Eranda (Castor)"],
        "remedies": ["Castor oil 1 tsp at night with warm water", "Shallaki + Guggulu combination", "Warm sesame oil joint massage", "Anti-inflammatory diet (avoid nightshades)"],
        "yoga": ["Trikonasana", "Tadasana", "Setu Bandhasana", "Swimming (best for joints)"],
        "notes": "Castor oil (Eranda) is THE primary Ayurvedic anti-inflammatory for joints (Vatahara)."
    },

    "dengue": {
        "herbs": ["Papaya leaf", "Giloy (Guduchi)", "Tulsi", "Neem", "Dalchini (Cinnamon)"],
        "remedies": ["Papaya leaf juice 30ml twice daily for platelet boost", "Giloy kadha twice daily", "Tulsi + black pepper decoction for fever", "Coconut water for hydration"],
        "yoga": ["Complete rest during acute phase"],
        "notes": "Papaya leaf has the strongest clinical evidence for dengue platelet recovery among herbal remedies."
    },

    "gastroenteritis": {
        "herbs": ["Parpati (special Ayurvedic preparation)", "Ginger", "Kutaja (Holarrhena)", "Bilva (Bael)", "Pomegranate"],
        "remedies": ["Bilva fruit pulp decoction for diarrhoea", "Kutajghan vati for GI infections", "ORS + coconut water for hydration", "Pomegranate juice (astringent)"],
        "yoga": ["Complete rest. No yoga during acute GI infection"],
        "notes": "Kutaja is THE classical Ayurvedic treatment for infective diarrhoea (Atisara)."
    },

    "drug reaction": {
        "herbs": ["Turmeric", "Neem", "Aloe vera", "Giloy", "Manjistha"],
        "remedies": ["Stop the causative drug immediately", "Aloe vera gel for skin reactions", "Giloy for detoxification support", "Manjistha blood purifier"],
        "yoga": ["Rest. Pranayama for respiratory reactions"],
        "notes": "First — stop the drug. Ayurveda supports detoxification post-drug reaction."
    },

    "dimorphic hemmorhoids(piles)": {
        "herbs": ["Haritaki", "Jimikand (Amorphophallus)", "Nagarmotha", "Triphala", "Nagkesar"],
        "remedies": ["Triphala powder at bedtime with warm water", "Jimikand (elephant foot yam) in diet", "Sitz bath with neem/turmeric water", "Arshoghni vati (classical formulation)", "High fibre diet"],
        "yoga": ["Ashwini mudra (anal contractions)", "Mulabandha", "Pawanmuktasana", "Avoid Nauli in acute stage"],
        "notes": "Arshkuthar Rasa and Arshoghni vati are classical Ayurvedic pile treatments. Jimikand is bheshajahar for piles."
    },

    "paralysis (brain hemorrhage)": {
        "herbs": ["Ashwagandha", "Bala (Sida cordifolia)", "Dashamula", "Brahmi", "Rasayana therapy"],
        "remedies": ["Abhyanga (full body oil massage for neurological recovery)", "Shirodhara (stress/neuro)", "Ashwagandha for nerve strengthening", "Bala oil massage"],
        "yoga": ["Physiotherapy-guided gentle movements", "Pranayama for recovery phase", "No yoga during acute stroke"],
        "notes": "Panchakarma (Basti, Nasya, Abhyanga) after acute management for rehabilitation support."
    },

    "(vertigo) paroymsal  positional vertigo": {
        "herbs": ["Brahmi", "Ashwagandha", "Jatamansi", "Vacha (Acorus calamus)", "Shankhapushpi"],
        "remedies": ["Brahmi ghee nasya", "Vacha + Brahmi decoction", "Avoid sudden head movements", "Ginger tea for nausea"],
        "yoga": ["Avoid inversions", "Shavasana", "Anulom Vilom (gentle)", "Trataka for balance"],
        "notes": "Epley maneuver (physical) is most effective. Brahmi supports vestibular function."
    },
}