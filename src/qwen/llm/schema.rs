use serde_json::{Map, Value, json};

/// Native decoder grammar and its equivalent JSON protocol for hosted models.
pub enum SchemaSpec {
    Schema(Value),
    Compact {
        schema: Value,
        grammar: String,
        fields: &'static [&'static str],
    },
    // Disjoint native branches can also use a compact grammar while hosted
    // strict decoders receive an object-rooted schema.
    GrammarAlternatives {
        native: Value,
        portable: Value,
        grammar: &'static str,
    },
    Alternatives {
        native: Value,
        portable: Value,
    },
}

impl From<Value> for SchemaSpec {
    fn from(schema: Value) -> Self {
        Self::Schema(schema)
    }
}

impl SchemaSpec {
    pub fn native(&self) -> &Value {
        match self {
            Self::Schema(s)
            | Self::Compact { schema: s, .. }
            | Self::Alternatives { native: s, .. }
            | Self::GrammarAlternatives { native: s, .. } => s,
        }
    }
    pub fn grammar(&self) -> Option<&str> {
        match self {
            Self::Compact { grammar, .. } => Some(grammar),
            Self::GrammarAlternatives { grammar, .. } => Some(grammar),
            _ => None,
        }
    }
    fn fields(&self) -> &[&str] {
        match self {
            Self::Compact { fields, .. } => fields,
            _ => &[],
        }
    }
    pub fn portable(&self) -> Value {
        let source = match self {
            Self::Alternatives { portable, .. } | Self::GrammarAlternatives { portable, .. } => {
                portable
            }
            _ => self.native(),
        };
        portable(source, self.fields())
    }
    pub fn canonicalize(&self, mut output: Value) -> Value {
        if let Self::Compact { schema, fields, .. } = self {
            restore(schema, fields, &mut output);
        }
        output
    }
}

fn portable(schema: &Value, fields: &[&str]) -> Value {
    if let Some(tuple) = schema["items"].as_array() {
        let properties: Map<_, _> = fields
            .iter()
            .zip(tuple)
            .map(|(&name, s)| (name.into(), portable(s, fields)))
            .collect();
        return json!({"type":"object","additionalProperties":false,"properties":properties,"required":fields});
    }
    if let Some(value) = schema.get("const") {
        return json!({"type":"string","enum":[value]});
    }
    let mut s = schema.clone();
    if s["type"] == "string"
        && let Some(keywords) = s.as_object_mut()
    {
        // Hosted decoders vary in their support for string length constraints.
        // The protocol checks the bounds on the decoded fact and its citations.
        keywords.remove("minLength");
        keywords.remove("maxLength");
    }
    let mut required = schema
        .get("required")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(props) = s.get_mut("properties").and_then(Value::as_object_mut) {
        for child in props.values_mut() {
            *child = portable(child, fields);
        }
        for key in props.keys() {
            if !required.iter().any(|existing| existing == key) {
                required.push(json!(key));
            }
        }
        s["required"] = Value::Array(required);
        s["additionalProperties"] = json!(false);
    }
    if let Some(child) = s.get_mut("items") {
        *child = portable(child, fields);
    }
    if let Some(choices) = s.get_mut("anyOf").and_then(Value::as_array_mut) {
        for choice in choices {
            *choice = portable(choice, fields);
        }
    }
    if s.get("enum").is_some() && s.get("type").is_none() {
        s["type"] = json!("string");
    }
    s
}

// Rebuild only positional entries. Leave incomplete entries invalid so the core can
// discard them independently, without losing valid siblings from the same window.
fn restore(schema: &Value, fields: &[&str], value: &mut Value) {
    if schema["items"].is_array() {
        if let Some(obj) = value.as_object_mut()
            && fields.iter().all(|&k| obj.contains_key(k))
        {
            *value = Value::Array(fields.iter().map(|&k| obj.remove(k).unwrap()).collect());
        }
    } else if let Some(items) = schema.get("items") {
        if let Some(entries) = value.as_array_mut() {
            for entry in entries {
                restore(items, fields, entry);
            }
        }
    } else if let Some(props) = schema["properties"].as_object() {
        for (key, child) in props {
            if let Some(item) = value.get_mut(key) {
                restore(child, fields, item);
            }
        }
    } else if let Some(choices) = schema["anyOf"].as_array()
        && let Some(choice) = choices
            .iter()
            .find(|s| s["type"] == "array" && value.is_array())
    {
        restore(choice, fields, value);
    }
}

pub(super) fn example(s: &Value) -> Value {
    if let Some(v) = s["enum"].get(0) {
        return v.clone();
    }
    if let Some(choices) = s["anyOf"].as_array()
        && let Some(choice) = choices
            .iter()
            .find(|s| s["type"] == "null")
            .or_else(|| choices.iter().find(|s| s["type"] == "array"))
            .or_else(|| choices.first())
    {
        return example(choice);
    }
    match s["type"].as_str() {
        Some("object") => Value::Object(
            s["properties"]
                .as_object()
                .into_iter()
                .flatten()
                .map(|(k, v)| (k.clone(), example(v)))
                .collect(),
        ),
        Some("array") => {
            let count = s["minItems"].as_u64().unwrap_or(1).min(6) as usize;
            Value::Array(vec![example(&s["items"]); count])
        }
        Some("integer") => s.get("minimum").cloned().unwrap_or(json!(0)),
        Some("boolean") => json!(false),
        Some("string") => json!(""),
        _ => Value::Null,
    }
}
