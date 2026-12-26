import { blocks, inlineParts } from '../markdown';

const inline = (text) =>
  inlineParts(text).map((part, i) => (part.bold ? <strong key={i}>{part.text}</strong> : part.text));

export default function Markdown({ text }) {
  return (
    <div className="markdown">
      {blocks(text).map((block, i) => {
        if (block.type === 'heading') return <h4 key={i}>{block.text}</h4>;
        if (block.type === 'text') return <p key={i}>{inline(block.text)}</p>;
        const items = block.items.map((item, j) => <li key={j}>{inline(item)}</li>);
        return block.type === 'numbers' ? <ol key={i} start={block.start}>{items}</ol> : <ul key={i}>{items}</ul>;
      })}
    </div>
  );
}
