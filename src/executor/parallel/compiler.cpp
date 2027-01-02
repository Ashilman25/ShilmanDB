#include "executor/parallel/compiler.hpp"
#include "catalog/catalog.hpp"
#include "common/exception.hpp"
#include "executor/parallel/basic_operators.hpp"
#include "executor/parallel/distinct_on.hpp"
#include "executor/parallel/expression.hpp"
#include "executor/parallel/hash_aggregate.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/materialize.hpp"
#include "executor/parallel/nested_loop_join.hpp"
#include "executor/parallel/scan_source.hpp"
#include "executor/parallel/set_ops.hpp"
#include "executor/parallel/sort.hpp"
#include "executor/parallel/values_source.hpp"
#include "executor/parallel/window.hpp"
#include "planner/nullability.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace shilmandb::parallel {

namespace {

// The enumerator's name, for error messages.
const char* PlanNodeTypeName(PlanNodeType type) {
    switch (type) {
        case PlanNodeType::SEQ_SCAN: return "SEQ_SCAN";
        case PlanNodeType::INDEX_SCAN: return "INDEX_SCAN";
        case PlanNodeType::FILTER: return "FILTER";
        case PlanNodeType::HASH_JOIN: return "HASH_JOIN";
        case PlanNodeType::NESTED_LOOP_JOIN: return "NESTED_LOOP_JOIN";
        case PlanNodeType::SORT: return "SORT";
        case PlanNodeType::AGGREGATE: return "AGGREGATE";
        case PlanNodeType::PROJECTION: return "PROJECTION";
        case PlanNodeType::LIMIT: return "LIMIT";
        case PlanNodeType::DISTINCT_ON: return "DISTINCT_ON";
        case PlanNodeType::VALUES: return "VALUES";
        case PlanNodeType::MATERIALIZE: return "MATERIALIZE";
        case PlanNodeType::CTE_SCAN: return "CTE_SCAN";
        case PlanNodeType::SET_OP: return "SET_OP";
        case PlanNodeType::WINDOW: return "WINDOW";
    }
    return "UNKNOWN";
}

// Every scan's table must have storage; checked before anything compiles.
void CheckTables(const PlanNode& node, Catalog& catalog) {
    const std::string* name = nullptr;
    if (node.type == PlanNodeType::SEQ_SCAN) name = &static_cast<const SeqScanPlanNode&>(node).table_name;
    if (node.type == PlanNodeType::INDEX_SCAN) name = &static_cast<const IndexScanPlanNode&>(node).table_name;
    if (name != nullptr) {
        const TableInfo* info = catalog.GetTable(*name);
        if (info == nullptr) throw DatabaseException(sqlstate::kUndefinedTable, "Table not found: " + *name);
        if (info->columnar == nullptr) throw DatabaseException(sqlstate::kObjectNotInPrerequisiteState, NeverLoadedError(*name));
    }
    for (const auto& child : node.children) CheckTables(*child, catalog);
}

// The slot holding column c; the child was asked for c, so it's there.
uint32_t SlotOf(const InputLayout& layout, uint32_t c) {
    const int slot = c < layout.slot_of_column.size() ? layout.slot_of_column[c] : -1;
    if (slot < 0 || static_cast<size_t>(slot) >= layout.slot_types.size()) {
        throw DatabaseException(sqlstate::kInternalError, "the parallel executor lost column " + std::to_string(c) + " of a child");
    }
    return static_cast<uint32_t>(slot);
}

// A plain column's slot precision in the layout, else 0 (the widest its type allows).
uint8_t PrecisionOf(const Expression* expr, const InputLayout& in) {
    const auto* ref = dynamic_cast<const ColumnRef*>(expr);
    if (ref == nullptr || !ref->bound_index) return 0;
    const uint32_t c = *ref->bound_index;
    const int slot = c < in.slot_of_column.size() ? in.slot_of_column[c] : -1;
    if (slot < 0 || static_cast<size_t>(slot) >= in.slot_precision.size()) return 0;
    return in.slot_precision[static_cast<size_t>(slot)];
}

// Slot k holds columns[k] of schema, and may be NULL when the schema says so.
void MarkNullable(InputLayout& layout, const Schema& schema, const std::vector<uint32_t>& columns) {
    layout.slot_nullable.assign(columns.size(), 0);
    for (size_t k = 0; k < columns.size(); ++k) layout.slot_nullable[k] = schema.GetColumn(columns[k]).nullable ? 1 : 0;
}

#ifndef NDEBUG
// Debug: a COUNT argument left out may not be NULL under the layout either,
// whenever the layout holds every column it reads.
void AssertCountArgumentNotNull(const Expression& arg, const InputLayout& in) {
    std::vector<uint32_t> read;
    CollectColumns(arg, read);
    for (uint32_t c : read) {
        if (c >= in.slot_of_column.size() || in.slot_of_column[c] < 0) return;
    }
    std::unique_ptr<CompiledExpr> compiled;
    try {
        compiled = CompiledExpr::Compile(arg, in);
    } catch (const std::exception&) {
        return;  // refused for another reason; COUNT never evaluates it
    }
    assert(!compiled->MayBeNull() && "COUNT left out an argument that may be NULL");
}
#endif

// A child's layout from its join's side: column c is child column c - offset.
InputLayout ShiftLayout(const InputLayout& child, uint32_t offset, uint32_t join_columns) {
    InputLayout out = child;
    out.slot_of_column.assign(join_columns, -1);
    for (size_t c = 0; c < child.slot_of_column.size() && c + offset < join_columns; ++c) out.slot_of_column[c + offset] = child.slot_of_column[c];
    return out;
}

// Adds c to a sorted list unless it's there.
void InsertSorted(std::vector<uint32_t>& columns, uint32_t c) {
    const auto at = std::lower_bound(columns.begin(), columns.end(), c);
    if (at == columns.end() || *at != c) columns.insert(at, c);
}

// A fused filter's predicate, or none.
const Expression* PredicateOf(const FilterPlanNode* filter) {
    return filter != nullptr ? filter->predicate.get() : nullptr;
}

// A hash join's key: its equality and the column it reads on each child.
struct JoinKey {
    const BinaryOp* eq{nullptr};
    uint32_t left{0};   // a left child column
    uint32_t right{0};  // a right child column, numbered as the right child does
};

// The first column with this name; table qualifiers are ignored.
std::optional<uint32_t> FirstNamed(const Schema& schema, const std::string& name) {
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        if (schema.GetColumn(i).name == name) return i;
    }
    return std::nullopt;
}

// With an id on either, both go by their binding: one each side, never by name.
// Otherwise a column found on one side only decides its side; else a qualified
// column, a before b, is taken as the left one; else a left, b right.
std::optional<std::pair<uint32_t, uint32_t>> ResolveKeyColumns(const ColumnRef& a, const ColumnRef& b, const Schema& left, const Schema& right) {
    if (a.column_id != 0 || b.column_id != 0) {
        if (!a.bound_index || !b.bound_index) return std::nullopt;
        const uint32_t split = left.GetColumnCount();
        const uint32_t ai = *a.bound_index;
        const uint32_t bi = *b.bound_index;
        if (ai < split && bi >= split) return std::make_pair(ai, bi - split);
        if (bi < split && ai >= split) return std::make_pair(bi, ai - split);
        return std::nullopt;
    }
    
    const std::optional<uint32_t> a_left = FirstNamed(left, a.column_name);
    const std::optional<uint32_t> a_right = FirstNamed(right, a.column_name);
    const std::optional<uint32_t> b_left = FirstNamed(left, b.column_name);
    const std::optional<uint32_t> b_right = FirstNamed(right, b.column_name);
    if (a_left && !a_right && b_right && !b_left) return std::make_pair(*a_left, *b_right);
    if (b_left && !b_right && a_right && !a_left) return std::make_pair(*b_left, *a_right);
    if (a_left && b_right && a.table_name) return std::make_pair(*a_left, *b_right);
    if (b_left && a_right && b.table_name) return std::make_pair(*b_left, *a_right);
    if (a_left && b_right) return std::make_pair(*a_left, *b_right);
    if (b_left && a_right) return std::make_pair(*b_left, *a_right);
    return std::nullopt;
}

// The first EQ of two columns that resolves to one column per child, searching
// ANDs left first. Unresolved columns go by name in each child's schema.
std::optional<JoinKey> FindJoinKey(const Expression& e, const Schema& left, const Schema& right) {
    if (e.type != ExprType::BINARY_OP) return std::nullopt;
    const auto& b = static_cast<const BinaryOp&>(e);
    if (b.op == BinaryOp::Op::AND) {
        if (std::optional<JoinKey> found = FindJoinKey(*b.left, left, right)) return found;
        return FindJoinKey(*b.right, left, right);
    }
    if (b.op != BinaryOp::Op::EQ || b.left->type != ExprType::COLUMN_REF || b.right->type != ExprType::COLUMN_REF) return std::nullopt;
    const auto columns = ResolveKeyColumns(static_cast<const ColumnRef&>(*b.left), static_cast<const ColumnRef&>(*b.right), left, right);
    if (!columns) return std::nullopt;
    return JoinKey{&b, columns->first, columns->second};
}

// A column reference bound to column c, for compiling a key found by name.
ColumnRef BoundColumn(const std::string& name, uint32_t c) {
    ColumnRef ref;
    ref.column_name = name;
    ref.bound_index = c;
    return ref;
}

// Makes slot `slot` of from the next slot of out, holding out's column c.
void AddSlot(InputLayout& out, uint32_t c, const InputLayout& from, uint32_t slot) {
    out.slot_of_column[c] = static_cast<int>(out.slot_types.size());
    out.slot_types.push_back(from.slot_types[slot]);
    out.slot_precision.push_back(slot < from.slot_precision.size() ? from.slot_precision[slot] : 0);
    out.slot_nullable.push_back(slot < from.slot_nullable.size() ? from.slot_nullable[slot] : 0);
}

// A join's columns read above it or by its predicate, split by side.
struct JoinSides {
    std::vector<uint32_t> left;   // left child columns, sorted
    std::vector<uint32_t> right;  // right child columns, numbered as the right child does, sorted
};

// Splits sorted join columns at the left child's column count.
JoinSides SplitSides(const std::vector<uint32_t>& columns, uint32_t left_count) {
    JoinSides sides;
    for (uint32_t c : columns) {
        if (c < left_count) {
            sides.left.push_back(c);
        } else {
            sides.right.push_back(c - left_count);
        }
    }
    return sides;
}

// Where a join's output columns sit, and which child slot each one copies.
struct JoinOutput {
    InputLayout layout;
    std::vector<uint32_t> left_slots;   // per left column: its slot in left batches
    std::vector<uint32_t> right_slots;  // per right column: its slot in right batches
};

// Every join hands up the left side's columns first, then the right side's.
JoinOutput LayOutJoin(const JoinSides& sides, uint32_t join_count, uint32_t left_count, const InputLayout& left_in, const InputLayout& right_in) {
    JoinOutput out;
    out.layout.slot_of_column.assign(join_count, -1);
    for (uint32_t c : sides.left) {
        out.left_slots.push_back(SlotOf(left_in, c));
        AddSlot(out.layout, c, left_in, out.left_slots.back());
    }
    for (uint32_t c : sides.right) {
        out.right_slots.push_back(SlotOf(right_in, c));
        AddSlot(out.layout, c + left_count, right_in, out.right_slots.back());
    }
    return out;
}

// An outer join pads the columns of each side it doesn't keep with NULLs, so their
// slots may hold one; the plan's nullability comes along too.
void MarkOuterJoinNullable(InputLayout& layout, const Schema& schema, const JoinSides& sides, uint32_t left_count, bool pad_left, bool pad_right) {
    for (uint32_t c : sides.left) layout.slot_nullable[static_cast<size_t>(layout.slot_of_column[c])] |= pad_left || schema.GetColumn(c).nullable ? 1 : 0;
    for (uint32_t c : sides.right) {
        const auto slot = static_cast<size_t>(layout.slot_of_column[c + left_count]);
        layout.slot_nullable[slot] = pad_right ? 1 : layout.slot_nullable[slot] | (schema.GetColumn(c + left_count).nullable ? 1 : 0);
    }
}

// Which sides a join keeps every row of: LEFT the left, RIGHT the right, FULL both.
// SINGLE keeps the left as LEFT does.
struct OuterSides {
    bool left{false};
    bool right{false};
};

OuterSides KeptSides(JoinType type) {
    switch (type) {
        case JoinType::INNER:
        case JoinType::CROSS:
        case JoinType::SEMI:
        case JoinType::ANTI:
        case JoinType::MARK: return {};
        case JoinType::LEFT:
        case JoinType::SINGLE: return {true, false};
        case JoinType::RIGHT: return {false, true};
        case JoinType::FULL: return {true, true};
    }
    return {};
}

// What a join of this type hands up: pairs (SINGLE's as LEFT's), or SEMI's, ANTI's
// and MARK's left rows.
JoinMode ModeOf(JoinType type) {
    switch (type) {
        case JoinType::INNER:
        case JoinType::CROSS:
        case JoinType::LEFT:
        case JoinType::RIGHT:
        case JoinType::FULL: return JoinMode::PAIRS;
        case JoinType::SEMI: return JoinMode::SEMI;
        case JoinType::ANTI: return JoinMode::ANTI;
        case JoinType::MARK: return JoinMode::MARK;
        case JoinType::SINGLE: return JoinMode::SINGLE;
    }
    throw DatabaseException(sqlstate::kInternalError, std::string("the parallel executor can't run a ") + JoinTypeName(type) + " join yet");
}

// A join's output columns: a pair's, the left's alone, or the left's and a mark.
uint32_t OutputColumns(JoinMode mode, uint32_t left_count, uint32_t pair_count) {
    if (mode == JoinMode::MARK) return left_count + 1;
    return KeepsLeftRows(mode) ? left_count : pair_count;
}

// The pair columns a join reads for what's needed above it. A MARK join's mark is
// column left_count above it but no pair column, so it isn't read from the right.
std::vector<uint32_t> PairColumns(const std::vector<uint32_t>& needed, JoinMode mode, uint32_t left_count) {
    std::vector<uint32_t> columns = needed;
    if (mode == JoinMode::MARK) columns.erase(std::remove(columns.begin(), columns.end(), left_count), columns.end());
    return columns;
}

// A SEMI, ANTI or MARK join's layout: the left side's part of its pair layout,
// whose left columns and slots come first. MARK's mark follows them: a nullable
// INTEGER, column left_count.
InputLayout LeftPart(InputLayout pair, uint32_t left_count, size_t left_slots, bool mark) {
    pair.slot_of_column.resize(left_count);
    pair.slot_types.resize(left_slots);
    pair.slot_precision.resize(left_slots, 0);
    pair.slot_nullable.resize(left_slots, 0);
    if (!mark) return pair;
    pair.slot_of_column.push_back(static_cast<int>(left_slots));
    pair.slot_types.push_back(VType{});
    pair.slot_precision.push_back(0);
    pair.slot_nullable.push_back(1);
    return pair;
}

// True for a LEFT join, the only outer join the nested-loop join runs, and SINGLE,
// which runs as one.
bool LeftOuter(JoinType type) {
    if (type == JoinType::RIGHT || type == JoinType::FULL) {
        throw DatabaseException(sqlstate::kInternalError, std::string("the parallel executor can't run a ") + JoinTypeName(type) + " join yet");
    }
    return type == JoinType::LEFT || type == JoinType::SINGLE;
}

// The smaller known estimate builds; an unknown builds the right, and a tie
// the side the planner marked. Tests may pick the side instead. MARK and SINGLE
// always build the right child, the subquery's side.
bool BuildsLeft(const HashJoinPlanNode& join) {
    if (join.join_type == JoinType::MARK || join.join_type == JoinType::SINGLE) return false;
    const int side = HashJoinBuildSideForTest();
    if (side >= 0) return side == 1;
    if (join.est_left_rows < 0 || join.est_right_rows < 0) return false;
    if (join.est_left_rows != join.est_right_rows) return join.est_left_rows < join.est_right_rows;
    return join.tie_builds_left;
}

// A LIMIT's row count and offset, never negative; no limit is the largest uint64_t.
std::pair<uint64_t, uint64_t> LimitRows(const LimitPlanNode& limit) {
    const auto offset = static_cast<uint64_t>(std::max<int64_t>(limit.offset, 0));
    if (limit.no_limit) return {std::numeric_limits<uint64_t>::max(), offset};
    return {static_cast<uint64_t>(std::max<int64_t>(limit.limit, 0)), offset};
}

// A pipeline being built, the limits inside it, and its operators that may
// answer HAVE_MORE_OUTPUT. Feeders are a UNION ALL's earlier branches: each
// shares every operator added after it, and ends in the same sink first.
struct Building {
    Pipeline pipeline{nullptr, {}, nullptr, {}};
    std::vector<const LimitOperator*> limits;
    std::vector<const Operator*> expanding;
    std::vector<Building> feeders;
};

// A set operation's branches in order. UNION ALL takes in UNION ALL
// children, and UNION any UNION, so their rows meet in one sink.
// side: 0 left, 1 right of the root.
void CollectBranches(const SetOpPlanNode& node, std::vector<const PlanNode*>& out, std::vector<int>& sides) {
    for (size_t i = 0; i < node.children.size(); ++i) {
        const PlanNode& child = *node.children[i];
        const auto* inner = child.type == PlanNodeType::SET_OP ? static_cast<const SetOpPlanNode*>(&child) : nullptr;
        const bool flattens = node.kind == SetOpKind::UNION && inner != nullptr && inner->kind == SetOpKind::UNION && (inner->all || !node.all);
        if (flattens) {
            const size_t first = sides.size();
            CollectBranches(*inner, out, sides);
            std::fill(sides.begin() + static_cast<std::ptrdiff_t>(first), sides.end(), static_cast<int>(i));
            continue;
        }
        out.push_back(&child);
        sides.push_back(static_cast<int>(i));
    }
}

// A reference bound to column c, owned, for building a predicate over counts.
std::unique_ptr<Expression> BoundRef(const std::string& name, uint32_t c) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = name;
    ref->bound_index = c;
    return ref;
}

// left op right, owned.
std::unique_ptr<Expression> Binary(BinaryOp::Op op, std::unique_ptr<Expression> left, std::unique_ptr<Expression> right) {
    auto bin = std::make_unique<BinaryOp>();
    bin->op = op;
    bin->left = std::move(left);
    bin->right = std::move(right);
    return bin;
}

// An INTEGER literal, owned.
std::unique_ptr<Expression> IntegerLiteral(int32_t v) {
    auto lit = std::make_unique<Literal>();
    lit->value = Value(v);
    return lit;
}

// A buffer's sink, the pipeline that fills it, and its columns as slots:
// buffer column k is slot k of layout.
struct Buffer {
    std::string name;  // what CteScan leaves name; empty for a pipeline cut short
    uint32_t id{0};    // a CteScan with this id reads it; 0 for none
    MaterializeSink* sink{nullptr};
    size_t pipeline{0};
    InputLayout layout;
};

// Builds pipelines from the plan. Streaming nodes join the pipeline being built;
// a breaker ends it in a sink and starts the next one from its source.
// Each node asks its child only for the columns read above it.
class PlanCompiler {
public:
    PlanCompiler(PhysicalPlan& plan, QueryContext& ctx) : plan_(plan), ctx_(ctx) {}

    // The root hands every output column to the result sink, which watches
    // the limits in its own pipeline.
    void CompileRoot(const PlanNode& root) {
        std::vector<uint32_t> all(root.output_schema.GetColumnCount());
        std::iota(all.begin(), all.end(), 0u);
        const InputLayout layout = Build(root, all);

        auto sink = std::make_unique<ResultSink>(root.output_schema, layout);
        CheckLimitsAboveExpanding();
        for (const LimitOperator* limit : current_.limits) sink->WatchLimit(&limit->Counter());
        plan_.result = sink.get();
        Close(Own(std::move(sink)), &root);
    }

private:
    // Done() stops a pipeline mid-batch. A watched limit below an operator still
    // expanding its batch would cut that batch short, so every limit must come after.
    // A join's streaming side ends its limits in a buffer, so this never fires.
    void CheckLimitsAboveExpanding() const {
        const auto check = [](const Building& building) {
            const auto& ops = building.pipeline.operators;
            const auto position = [&](const Operator* op) { return std::find(ops.begin(), ops.end(), op) - ops.begin(); };
            for (const LimitOperator* limit : building.limits) {
                for (const Operator* op : building.expanding) {
                    if (position(limit) <= position(op)) throw DatabaseException(sqlstate::kFeatureNotSupported, "the parallel executor can't run a LIMIT below a join");
                }
            }
        };
        check(current_);
        for (const Building& feeder : current_.feeders) check(feeder);
    }

    // Compiles node's subtree; returns where node's output columns sit in its batches.
    // needed lists node's output columns read above it, sorted.
    InputLayout Build(const PlanNode& node, const std::vector<uint32_t>& needed) {
        switch (node.type) {
            case PlanNodeType::SEQ_SCAN:
                return Scan(static_cast<const SeqScanPlanNode&>(node), nullptr, needed);
            case PlanNodeType::INDEX_SCAN:
                return IndexScan(static_cast<const IndexScanPlanNode&>(node), nullptr, needed);
            case PlanNodeType::FILTER: {
                const auto& filter = static_cast<const FilterPlanNode&>(node);
                const PlanNode& child = *filter.children[0];
                if (child.type == PlanNodeType::SEQ_SCAN) {
                    return Scan(static_cast<const SeqScanPlanNode&>(child), &filter, needed);
                }
                if (child.type == PlanNodeType::INDEX_SCAN) {
                    return IndexScan(static_cast<const IndexScanPlanNode&>(child), &filter, needed);
                }
                return Filter(filter, needed);
            }
            case PlanNodeType::PROJECTION:
                return Projection(static_cast<const ProjectionPlanNode&>(node), needed);
            case PlanNodeType::LIMIT: {
                const auto& limit = static_cast<const LimitPlanNode&>(node);
                if (limit.children[0]->type == PlanNodeType::SORT) {
                    return Sort(static_cast<const SortPlanNode&>(*limit.children[0]), needed, &limit);
                }
                return Limit(limit, needed);
            }
            case PlanNodeType::SORT:
                return Sort(static_cast<const SortPlanNode&>(node), needed, nullptr);
            case PlanNodeType::DISTINCT_ON:
                return DistinctOn(static_cast<const DistinctOnPlanNode&>(node), needed);
            case PlanNodeType::NESTED_LOOP_JOIN:
                return NestedLoopJoin(static_cast<const NestedLoopJoinPlanNode&>(node), needed);
            case PlanNodeType::HASH_JOIN:
                return HashJoin(static_cast<const HashJoinPlanNode&>(node), needed);
            case PlanNodeType::AGGREGATE:
                return HashAggregate(static_cast<const AggregatePlanNode&>(node));
            case PlanNodeType::VALUES:
                return Values(static_cast<const ValuesPlanNode&>(node), needed);
            case PlanNodeType::MATERIALIZE:
                return Materialize(static_cast<const MaterializePlanNode&>(node), needed);
            case PlanNodeType::CTE_SCAN:
                return CteScan(static_cast<const CteScanPlanNode&>(node), needed);
            case PlanNodeType::SET_OP:
                return SetOperation(static_cast<const SetOpPlanNode&>(node), needed);
            case PlanNodeType::WINDOW:
                return Window(static_cast<const WindowPlanNode&>(node), needed);
            default:
                break;
        }
        throw DatabaseException(sqlstate::kFeatureNotSupported, std::string("the parallel executor can't run ") + PlanNodeTypeName(node.type) + " yet");
    }

    // Slot k holds needed[k]; NUMERIC slots carry their precision so sums can stay narrow.
    // A fused predicate's columns are read inside the scan and never handed up.
    ScanSpec SpecFor(const std::string& table_name, const Schema& schema, const std::optional<std::vector<uint32_t>>& read_columns, const Expression* predicate, const std::vector<uint32_t>& needed) {
        const TableInfo& info = *ctx_.catalog->GetTable(table_name);
        const ColumnarTable* table = info.columnar.get();
        if (schema.GetColumnCount() != table->Meta().columns.size()) {
            throw DatabaseException(sqlstate::kInternalError, "the parallel executor: the plan's columns don't match table " + table_name);
        }

        ScanSpec spec;
        spec.table = table_name;
        spec.columns = needed;
        (void)ColumnarReadColumns(info, read_columns);  // checks the plan's listed columns exist
        if (predicate != nullptr) AddConjuncts(spec, *table, *predicate);
#ifndef NDEBUG
        // An index key may be unlisted when its predicate was used up; it isn't read.
        if (read_columns) {
            std::vector<uint32_t> read = needed;
            read.insert(read.end(), spec.single_column.begin(), spec.single_column.end());
            for (const auto& columns : spec.multi_columns) read.insert(read.end(), columns.begin(), columns.end());
            for (uint32_t c : read) {
                const bool listed = std::find(read_columns->begin(), read_columns->end(), c) != read_columns->end();
                assert(listed && "a scan reads a column its plan doesn't list");
            }
        }
#endif
        return spec;
    }

    // Row groups whose min and max rule out a match are never read.
    // A filter right above runs inside; it has no time of its own.
    InputLayout Scan(const SeqScanPlanNode& scan, const FilterPlanNode* filter, const std::vector<uint32_t>& needed) {
        ScanSpec spec = SpecFor(scan.table_name, scan.output_schema, scan.read_columns, PredicateOf(filter), needed);
        for (const auto& conj : scan.skip_conjuncts) spec.skip_conjuncts.push_back(conj.get());
        SetSource(MakeScanSource(std::move(spec)), &scan, filter);
        InputLayout layout = ScanLayout(*ctx_.catalog->GetTable(scan.table_name)->columnar, needed);
        MarkNullable(layout, scan.output_schema, needed);
        return layout;
    }

    // The same scan over the index's matches, [low, high] inclusive.
    // Rows come in row-position order; a filter right above still runs inside.
    InputLayout IndexScan(const IndexScanPlanNode& scan, const FilterPlanNode* filter, const std::vector<uint32_t>& needed) {
        if (ctx_.catalog->GetIndex(scan.index_name) == nullptr) throw DatabaseException(sqlstate::kInternalError, "IndexScanExecutor: index not found: " + scan.index_name);
        ScanSpec spec = SpecFor(scan.table_name, scan.output_schema, scan.read_columns, PredicateOf(filter), needed);
        SetSource(MakeIndexScanSource(std::move(spec), scan.index_name, scan.low_key, scan.high_key), &scan, filter);
        InputLayout layout = ScanLayout(*ctx_.catalog->GetTable(scan.table_name)->columnar, needed);
        MarkNullable(layout, scan.output_schema, needed);
        return layout;
    }

    // Rows of constants in one morsel; no page is read. Slot k holds needed[k].
    // Rows with columns evaluate only the needed cells, once, here. A FROM folded away
    // has no rows, its slots typed as a scan's, so readers compile the same.
    InputLayout Values(const ValuesPlanNode& values, const std::vector<uint32_t>& needed) {
        InputLayout layout;
        layout.slot_of_column.assign(values.output_schema.GetColumnCount(), -1);
        if (!values.rows.empty() && !needed.empty()) {
            std::vector<TypeId> results;
            for (uint32_t c : needed) results.push_back(values.output_schema.GetColumn(c).type);

            std::vector<std::vector<const Expression*>> cells(values.rows.size());
            for (size_t r = 0; r < values.rows.size(); ++r) {
                for (uint32_t c : needed) cells[r].push_back(values.rows[r].at(c).get());
            }

            std::vector<ValuesColumn> columns = EvaluateValues(cells, results);
            for (size_t k = 0; k < needed.size(); ++k) {
                layout.slot_of_column[needed[k]] = static_cast<int>(k);
                layout.slot_types.push_back(columns[k].type);
                layout.slot_precision.push_back(0);
                layout.slot_nullable.push_back(values.output_schema.GetColumn(needed[k]).nullable || !columns[k].nulls.empty() ? 1 : 0);
            }
            SetSource(MakeValuesSource(values.rows.size(), std::move(columns)), &values);
            return layout;
        }
        for (size_t k = 0; k < needed.size(); ++k) {
            const Column& column = values.output_schema.GetColumn(needed[k]);
            layout.slot_of_column[needed[k]] = static_cast<int>(k);
            layout.slot_types.push_back(VTypeOf(column.storage_type));
            layout.slot_precision.push_back(column.storage_type.id == ColumnTypeId::NUMERIC ? column.storage_type.precision : 0);
            layout.slot_nullable.push_back(column.nullable ? 1 : 0);
        }
        SetSource(MakeValuesSource(values.rows.size(), layout.slot_types), &values);
        return layout;
    }

    // The batch passes through, so the filter's layout is its child's.
    // Columns only the predicate reads ride upward too, so a sink that keeps
    // its input must copy just the columns it needs, never every slot.
    InputLayout Filter(const FilterPlanNode& filter, const std::vector<uint32_t>& needed) {
        std::vector<uint32_t> child_needed = needed;
        CollectColumns(*filter.predicate, child_needed);
        const InputLayout layout = Build(*filter.children[0], child_needed);
        AddOperator(std::make_unique<FilterOperator>(CompiledExpr::Compile(*filter.predicate, layout)), &filter);
        return layout;
    }

    // Computes only the needed outputs; slot k holds needed[k]. A slot may be NULL
    // when the plan says so or its compiled expression may give NULL.
    InputLayout Projection(const ProjectionPlanNode& projection, const std::vector<uint32_t>& needed) {
        assert(projection.expressions.size() == projection.output_schema.GetColumnCount());
        std::vector<uint32_t> child_needed;
        for (uint32_t c : needed) CollectColumns(*projection.expressions[c], child_needed);
        const InputLayout in = Build(*projection.children[0], child_needed);

        InputLayout out;
        MarkNullable(out, projection.output_schema, needed);
        std::vector<std::unique_ptr<CompiledExpr>> expressions;
        for (uint32_t c : needed) {
            expressions.push_back(CompiledExpr::Compile(*projection.expressions[c], in));
            if (expressions.back()->MayBeNull()) out.slot_nullable[expressions.size() - 1] = 1;
        }
        auto op = std::make_unique<ProjectionOperator>(std::move(expressions));

        out.slot_of_column.assign(projection.output_schema.GetColumnCount(), -1);
        for (size_t k = 0; k < needed.size(); ++k) out.slot_of_column[needed[k]] = static_cast<int>(k);
        out.slot_types = op->OutputTypes();
        AddOperator(std::move(op), &projection);
        return out;
    }

    // A result sink in this pipeline watches the counter, stopping workers at
    // offset + limit. Which rows the offset skips is unspecified.
    InputLayout Limit(const LimitPlanNode& limit, const std::vector<uint32_t>& needed) {
        const InputLayout layout = Build(*limit.children[0], needed);
        const auto [count, offset] = LimitRows(limit);
        auto op = std::make_unique<LimitOperator>(count, offset);
        // Above a UNION ALL its branches share the one counter.
        current_.limits.push_back(op.get());
        for (Building& feeder : current_.feeders) feeder.limits.push_back(op.get());
        AddOperator(std::move(op), &limit);
        return layout;
    }

    // Runs in the pipeline its sort starts, whose one ordered morsel makes the runs it
    // reads. The batch passes through, so its layout is the sort's.
    InputLayout DistinctOn(const DistinctOnPlanNode& node, const std::vector<uint32_t>& needed) {
        if (node.children[0]->type != PlanNodeType::SORT) {
            throw DatabaseException(sqlstate::kInternalError, "the parallel executor runs DISTINCT ON only right above its sort");
        }
        std::vector<uint32_t> child_needed = needed;
        for (const auto& key : node.on_exprs) CollectColumns(*key, child_needed);
        const InputLayout layout = Build(*node.children[0], child_needed);

        std::vector<std::unique_ptr<CompiledExpr>> keys;
        for (const auto& key : node.on_exprs) keys.push_back(CompiledExpr::Compile(*key, layout));
        AddOperator(std::make_unique<DistinctOnOperator>(std::move(keys)), &node);
        return layout;
    }

    // A breaker: the child's pipeline ends in the sort's sink, and the next pipeline
    // starts from its source. Slot k holds needed[k]; a LIMIT above becomes its top n
    // of limit + offset rows, the source dropping the offset's, and reports the rows
    // handed up. Its own time is only the result sink's, when it is the root.
    InputLayout Sort(const SortPlanNode& sort, const std::vector<uint32_t>& needed, const LimitPlanNode* limit) {
        std::vector<uint32_t> child_needed = needed;
        for (const auto& item : sort.order_by) CollectColumns(*item.expr, child_needed);
        const InputLayout in = Build(*sort.children[0], child_needed);

        SortSpec spec;
        for (const auto& item : sort.order_by) {
            spec.keys.push_back(CompiledExpr::Compile(*item.expr, in));
            spec.ascending.push_back(item.ascending);
            spec.nulls_first.push_back(item.nulls_first.value_or(!item.ascending));
        }
        if (limit != nullptr) {
            // LIMIT 0 keeps nothing, so its top n holds no row for the offset.
            const auto [count, offset] = LimitRows(*limit);
            constexpr auto kLargest = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            if (count == 0) {
                spec.limit = 0;
            } else {
                if (!limit->no_limit) spec.limit = static_cast<int64_t>(std::min(SaturatingAdd(count, offset), kLargest));
                spec.offset = offset;
            }
        }
        InputLayout out;
        out.slot_of_column.assign(sort.output_schema.GetColumnCount(), -1);
        for (uint32_t c : needed) {
            const uint32_t slot = SlotOf(in, c);
            spec.columns.push_back(slot);
            spec.types.push_back(in.slot_types[slot]);
            AddSlot(out, c, in, slot);
        }

        auto parts = MakeSort(std::move(spec));
        const size_t sorted = Close(Own(std::move(parts.first)), &sort);
        SetSource(std::move(parts.second), &sort, limit);
        current_.pipeline.depends_on.push_back(sorted);
        return out;
    }

    // A breaker: the child's pipeline ends in the aggregate's sink, and the next
    // pipeline starts from its source, which emits output column c as slot c.
    // COUNT reads its argument only when it may be NULL; else it counts rows.
    InputLayout HashAggregate(const AggregatePlanNode& agg) {
        const size_t key_count = agg.group_by_exprs.size();
        const size_t agg_count = agg.aggregate_funcs.size();
        if (agg.aggregate_exprs.size() != agg_count || agg.output_schema.GetColumnCount() != key_count + agg_count) {
            throw DatabaseException(sqlstate::kFeatureNotSupported, "the parallel executor groups only by plain columns");
        }

        const auto reads_arg = [&](size_t i) {
            const Expression* arg = agg.aggregate_exprs[i].get();
            if (arg == nullptr) return false;
            return agg.aggregate_funcs[i] != Aggregate::Func::COUNT || MayBeNull(*arg, agg.children[0]->output_schema);
        };
        std::vector<uint32_t> child_needed;
        for (const auto& key : agg.group_by_exprs) CollectColumns(*key, child_needed);
        for (size_t i = 0; i < agg_count; ++i) {
            if (reads_arg(i)) CollectColumns(*agg.aggregate_exprs[i], child_needed);
        }
        const InputLayout in = Build(*agg.children[0], child_needed);

        // Plain-column keys and MIN / MAX keep their precision; sums are wide, checked.
        AggregateSpec spec;
        InputLayout out;
        for (const auto& key : agg.group_by_exprs) {
            spec.keys.push_back(CompiledExpr::Compile(*key, in));
            spec.out_types.push_back(spec.keys.back()->Type());
            spec.key_nullable.push_back(spec.keys.back()->MayBeNull() ? 1 : 0);
            out.slot_precision.push_back(PrecisionOf(key.get(), in));
        }

        // A COUNT argument that compiles to one that can't be NULL is dropped: COUNT(*).
        for (size_t i = 0; i < agg_count; ++i) {
            const Aggregate::Func func = agg.aggregate_funcs[i];
            spec.funcs.push_back(func);
            spec.args.push_back(reads_arg(i) ? CompiledExpr::Compile(*agg.aggregate_exprs[i], in) : nullptr);
            if (func == Aggregate::Func::COUNT && spec.args.back() && !spec.args.back()->MayBeNull()) spec.args.back().reset();
#ifndef NDEBUG
            if (func == Aggregate::Func::COUNT && !spec.args.back() && agg.aggregate_exprs[i] && agg.aggregate_exprs[i]->type != ExprType::STAR) {
                AssertCountArgumentNotNull(*agg.aggregate_exprs[i], in);
            }
#endif
            spec.arg_nullable.push_back(spec.args.back() && spec.args.back()->MayBeNull() ? 1 : 0);
            spec.out_types.push_back(AggregateOutputType(func, spec.args.back().get()));
            const bool extreme = func == Aggregate::Func::MIN || func == Aggregate::Func::MAX;
            out.slot_precision.push_back(extreme ? PrecisionOf(agg.aggregate_exprs[i].get(), in) : 0);
        }
        
        spec.global = key_count == 0;
        out.slot_of_column.resize(key_count + agg_count);
        std::iota(out.slot_of_column.begin(), out.slot_of_column.end(), 0);
        out.slot_types = spec.out_types;
        std::vector<uint32_t> all(key_count + agg_count);
        std::iota(all.begin(), all.end(), 0u);
        MarkNullable(out, agg.output_schema, all);
        // What the aggregate may emit as NULL, beside what the plan says.
        for (size_t k = 0; k < key_count; ++k) out.slot_nullable[k] |= spec.key_nullable[k];
        for (size_t i = 0; i < agg_count; ++i) {
            const bool counts = agg.aggregate_funcs[i] == Aggregate::Func::COUNT || agg.aggregate_funcs[i] == Aggregate::Func::SUM_COUNTS;
            if (!counts && (spec.global || spec.arg_nullable[i] != 0)) out.slot_nullable[key_count + i] = 1;
        }

        auto parts = MakeHashAggregate(std::move(spec));
        const size_t grouped = Close(Own(std::move(parts.first)), &agg);
        SetSource(std::move(parts.second), &agg);
        current_.pipeline.depends_on.push_back(grouped);
        return out;
    }

    // A breaker: the child's pipeline ends in the window's sink, and the next starts from
    // its source. Hands up only what's read above, and computes only those calls; when
    // none is read, the rows pass through unsorted. count(x) reads x only when it may be NULL.
    InputLayout Window(const WindowPlanNode& node, const std::vector<uint32_t>& needed) {
        const Schema& child = node.children[0]->output_schema;
        const auto is_needed = [&](uint32_t c) { return std::binary_search(needed.begin(), needed.end(), c); };
        struct Computed {
            const WindowPlanNode::Call* call;
            uint32_t value;                // its value's column in the node's schema
            std::optional<uint32_t> flag;  // its default flag's, when that's read
            bool reads_args;
        };

        std::vector<Computed> computed;
        uint32_t next = child.GetColumnCount();
        for (const WindowPlanNode::Call& call : node.calls) {
            const uint32_t value = next++;
            const std::optional<uint32_t> flag = call.flags_default ? std::optional<uint32_t>(next++) : std::nullopt;
            const bool flagged = flag && is_needed(*flag);
            if (!is_needed(value) && !flagged) continue;
            const bool counts = call.func == WindowFunc::AGGREGATE && call.aggregate == Aggregate::Func::COUNT;
            const bool reads_args = !counts || call.args.empty() || MayBeNull(*call.args.front(), child);
            computed.push_back(Computed{&call, value, flagged ? flag : std::nullopt, reads_args});
        }
        if (next != node.output_schema.GetColumnCount()) throw DatabaseException(sqlstate::kInternalError, "a window's columns don't match its calls");

        std::vector<uint32_t> kept;
        for (const uint32_t c : needed) {
            if (c < child.GetColumnCount()) kept.push_back(c);
        }

        std::vector<uint32_t> child_needed = kept;
        if (!computed.empty()) {
            for (const auto& key : node.partition_by) CollectColumns(*key, child_needed);
            for (const auto& item : node.order_by) CollectColumns(*item.expr, child_needed);
        }

        for (const Computed& c : computed) {
            for (const auto& arg : c.call->args) {
                if (c.reads_args) CollectColumns(*arg, child_needed);
            }
        }
        const InputLayout in = Build(*node.children[0], child_needed);

        WindowSpec spec;
        InputLayout out;
        out.slot_of_column.assign(node.output_schema.GetColumnCount(), -1);
        for (const uint32_t c : kept) {
            const uint32_t slot = SlotOf(in, c);
            spec.columns.push_back(slot);
            spec.types.push_back(in.slot_types[slot]);
            AddSlot(out, c, in, slot);
        }
        
        if (computed.empty()) {
            std::vector<std::unique_ptr<CompiledExpr>> same;
            for (const uint32_t c : kept) same.push_back(CompiledExpr::Compile(*BoundRef(child.GetColumn(c).name, c), in));
            AddOperator(std::make_unique<ProjectionOperator>(std::move(same)), &node);
            return out;
        }

        for (const auto& key : node.partition_by) spec.partition_keys.push_back(CompiledExpr::Compile(*key, in));
        for (const auto& item : node.order_by) {
            spec.order_keys.push_back(CompiledExpr::Compile(*item.expr, in));
            spec.ascending.push_back(item.ascending);
            spec.nulls_first.push_back(item.nulls_first.value_or(!item.ascending));
        }
        const auto add_slot = [&](uint32_t c, const VType& type, uint8_t precision, bool nullable) {
            out.slot_of_column[c] = static_cast<int>(out.slot_types.size());
            out.slot_types.push_back(type);
            out.slot_precision.push_back(precision);
            out.slot_nullable.push_back(nullable ? 1 : 0);
        };
        
        for (const Computed& c : computed) {
            WindowCallSpec call;
            call.func = c.call->func;
            call.aggregate = c.call->aggregate;
            call.order_keys = c.call->order_keys;
            call.flags_default = c.flag.has_value();
            for (const auto& arg : c.call->args) {
                if (c.reads_args) call.args.push_back(CompiledExpr::Compile(*arg, in));
            }
            const bool nullable = WindowMayBeNull(call);
            const bool planned = node.output_schema.GetColumn(c.value).nullable;
            // The planner and the operator each say when a value may be NULL. Given they agree
            // on the argument they must agree on the call, or what's above could miss a NULL.
            const bool same_args = call.args.empty() || call.args.front()->MayBeNull() == MayBeNull(*c.call->args.front(), child);
            if (same_args && nullable != planned) throw DatabaseException(sqlstate::kInternalError, "the plan and the executor disagree on a window's NULLs");
            // A value taken from its argument is no wider than it.
            const bool sums = call.func == WindowFunc::AGGREGATE && call.aggregate != Aggregate::Func::MIN && call.aggregate != Aggregate::Func::MAX;
            const uint8_t precision = call.args.empty() || sums ? 0 : PrecisionOf(c.call->args.front().get(), in);
            add_slot(c.value, WindowOutputType(call), precision, nullable || planned);
            if (c.flag) add_slot(*c.flag, VType{}, 0, false);
            spec.calls.push_back(std::move(call));
        }

        auto parts = MakeWindow(std::move(spec));
        const size_t sorted = Close(Own(std::move(parts.first)), &node);
        SetSource(std::move(parts.second), &node);
        current_.pipeline.depends_on.push_back(sorted);
        return out;
    }

    // The right side runs first, into the join's sink; left batches stream through
    // the join. Candidate slots: the needed and predicate columns, left ones first.
    // A LEFT join pads each left row no pair passed with NULL right columns, as SINGLE does.
    // SEMI and ANTI hand up the left slots alone, MARK with its mark; the predicate
    // still reads a pair.
    InputLayout NestedLoopJoin(const NestedLoopJoinPlanNode& join, const std::vector<uint32_t>& needed) {
        const JoinMode mode = ModeOf(join.join_type);
        const bool left_outer = LeftOuter(join.join_type);
        if (join.null_safe_key) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's nested-loop join has no NULL-safe keys");
        const PlanNode& left = *join.children[0];
        const PlanNode& right = *join.children[1];
        const uint32_t left_count = left.output_schema.GetColumnCount();
        const uint32_t pair_count = left_count + right.output_schema.GetColumnCount();
        assert(join.output_schema.GetColumnCount() == OutputColumns(mode, left_count, pair_count));

        std::vector<uint32_t> columns = PairColumns(needed, mode, left_count);
        if (join.predicate) CollectColumns(*join.predicate, columns);
        if (join.mark_null_predicate) CollectColumns(*join.mark_null_predicate, columns);
        const JoinSides sides = SplitSides(columns, left_count);

        // The right side gets a pipeline of its own; it closes once the join's
        // predicate, which needs both sides' layouts, is compiled.
        Building outer = std::exchange(current_, Building{});
        const InputLayout right_in = Build(right, sides.right);
        Building right_side = std::exchange(current_, std::move(outer));
        const InputLayout left_in = EndLimits(Build(left, sides.left), sides.left);

        JoinOutput out = LayOutJoin(sides, pair_count, left_count, left_in, right_in);
        if (left_outer) MarkOuterJoinNullable(out.layout, join.output_schema, sides, left_count, false, true);
        const size_t left_slots = out.left_slots.size();
        NestedLoopSpec spec;
        spec.left_slots = std::move(out.left_slots);
        spec.right_slots = std::move(out.right_slots);
        spec.types = out.layout.slot_types;
        if (join.predicate) spec.predicate = CompiledExpr::Compile(*join.predicate, out.layout);
        if (join.mark_null_predicate) spec.mark_null = CompiledExpr::Compile(*join.mark_null_predicate, out.layout);
        spec.left_outer = left_outer;
        spec.mode = mode;
        spec.null_aware = join.null_aware;

        auto parts = MakeNestedLoopJoin(std::move(spec));
        ctx_.nested_loop_join = true;  // its right side can't spill, so no breaker keeps the floors
        current_.pipeline.depends_on.push_back(Close(std::move(right_side), Own(std::move(parts.first)), &join));
        current_.expanding.push_back(parts.second.get());
        AddOperator(std::move(parts.second), &join);
        if (KeepsLeftRows(mode)) return LeftPart(std::move(out.layout), left_count, left_slots, mode == JoinMode::MARK);
        return std::move(out.layout);
    }

    // The build child runs first, into the join's sink; probe batches stream through
    // the join. BuildsLeft picks the side to build.
    // An outer join pads the rows of each side it keeps that no pair kept with
    // NULLs: as they probe, or after the probe when that side builds.
    // Output slots: the needed and residual columns, left ones first.
    // SEMI and ANTI hand up the left slots alone, MARK with its mark; the residual
    // still reads a pair. MARK and SINGLE always build the right child.
    InputLayout HashJoin(const HashJoinPlanNode& join, const std::vector<uint32_t>& needed) {
        const JoinMode mode = ModeOf(join.join_type);
        const OuterSides kept = KeptSides(join.join_type);
        const PlanNode& left = *join.children[0];
        const PlanNode& right = *join.children[1];
        const uint32_t left_count = left.output_schema.GetColumnCount();
        const uint32_t join_count = left_count + right.output_schema.GetColumnCount();  // a pair's columns
        assert(join.output_schema.GetColumnCount() == OutputColumns(mode, left_count, join_count));

        const std::optional<JoinKey> key = join.join_predicate ? FindJoinKey(*join.join_predicate, left.output_schema, right.output_schema) : std::nullopt;
        if (!key) throw DatabaseException(sqlstate::kInternalError, "HashJoinExecutor: no equi-join predicate found");
        const ColumnRef left_key = BoundColumn(left.output_schema.GetColumn(key->left).name, key->left);
        const ColumnRef right_key = BoundColumn(right.output_schema.GetColumn(key->right).name, left_count + key->right);
        std::vector<const Expression*> rest;
        SplitAnd(*join.join_predicate, rest);
        rest.erase(std::remove(rest.begin(), rest.end(), key->eq), rest.end());

        // Each side hands up its output and residual columns, plus its key.
        std::vector<uint32_t> columns = PairColumns(needed, mode, left_count);
        for (const Expression* e : rest) CollectColumns(*e, columns);
        if (join.mark_null_predicate) CollectColumns(*join.mark_null_predicate, columns);
        const JoinSides sides = SplitSides(columns, left_count);
        std::vector<uint32_t> left_read = sides.left;
        std::vector<uint32_t> right_read = sides.right;
        InsertSorted(left_read, key->left);
        InsertSorted(right_read, key->right);

        // The build side gets a pipeline of its own, closed once the join is made.
        const bool build_left = BuildsLeft(join);
        Building outer = std::exchange(current_, Building{});
        const InputLayout build_in = Build(build_left ? left : right, build_left ? left_read : right_read);
        Building build_side = std::exchange(current_, std::move(outer));
        const std::vector<uint32_t>& probe_read = build_left ? right_read : left_read;
        const InputLayout probe_in = EndLimits(Build(build_left ? right : left, probe_read), probe_read);
        const InputLayout& left_in = build_left ? build_in : probe_in;
        const InputLayout& right_in = build_left ? probe_in : build_in;

        JoinOutput out = LayOutJoin(sides, join_count, left_count, left_in, right_in);
        if (kept.left || kept.right) MarkOuterJoinNullable(out.layout, join.output_schema, sides, left_count, kept.right, kept.left);
        JoinSpec spec;
        auto left_expr = CompiledExpr::Compile(left_key, ShiftLayout(left_in, 0, join_count));
        auto right_expr = CompiledExpr::Compile(right_key, ShiftLayout(right_in, left_count, join_count));
        spec.build_key = std::move(build_left ? left_expr : right_expr);
        spec.probe_key = std::move(build_left ? right_expr : left_expr);
        spec.build_payload = build_left ? out.left_slots : out.right_slots;
        spec.probe_slots = build_left ? out.right_slots : out.left_slots;
        spec.types = out.layout.slot_types;
        spec.residual = CompiledExpr::CompileAnd(rest, out.layout);
        spec.build_left = build_left;
        spec.left_outer = kept.left;
        spec.right_outer = kept.right;
        spec.mode = mode;
        spec.null_aware = join.null_aware;
        if (join.mark_null_predicate) spec.mark_null = CompiledExpr::Compile(*join.mark_null_predicate, out.layout);
        spec.null_safe = join.null_safe_key;
        const size_t left_slots = out.left_slots.size();

        auto parts = MakeHashJoin(std::move(spec));
        current_.pipeline.depends_on.push_back(Close(std::move(build_side), Own(std::move(parts.first)), &join));
        current_.expanding.push_back(parts.second.get());
        AddOperator(std::move(parts.second), &join);
        if (KeepsLeftRows(mode)) return LeftPart(std::move(out.layout), left_count, left_slots, mode == JoinMode::MARK);
        return std::move(out.layout);
    }

    // A breaker: the definition runs once into a buffer, in a pipeline of its own.
    // Then the second child compiles here, its CteScan leaves reading the buffer.
    // An inner Materialize of the same name hides this one inside its second child.
    InputLayout Materialize(const MaterializePlanNode& node, const std::vector<uint32_t>& needed) {
        if (node.children.size() != 2) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's Materialize needs a definition and a reader");
        const PlanNode& definition = *node.children[0];
        std::vector<uint32_t> all(definition.output_schema.GetColumnCount());
        std::iota(all.begin(), all.end(), 0u);

        Building outer = std::exchange(current_, Building{});
        Buffer buffer = EndInBuffer(Build(definition, all), all, &node);
        current_ = std::move(outer);
        buffer.name = node.name;
        buffer.id = node.buffer_id;
        buffers_.push_back(std::move(buffer));
        const InputLayout out = Build(*node.children[1], needed);
        buffers_.pop_back();
        return out;
    }

    // Reads the nearest enclosing buffer of this name, and of its buffer id when it
    // has one; its pipeline must run first. Column c is the definition's column c.
    InputLayout CteScan(const CteScanPlanNode& scan, const std::vector<uint32_t>& needed) {
        const auto found = std::find_if(buffers_.rbegin(), buffers_.rend(), [&](const Buffer& b) {
            return b.name == scan.name && (scan.buffer_id == 0 || b.id == scan.buffer_id);
        });

        if (found == buffers_.rend()) throw DatabaseException(sqlstate::kInternalError, "the parallel executor found no buffer named " + scan.name);
        const uint32_t width = scan.output_schema.GetColumnCount();
        if (width != found->layout.slot_types.size()) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's CTE scan " + scan.name + " has other columns than its buffer");
        InputLayout out = ReadBuffer(*found, needed, needed, width, &scan);
        for (size_t k = 0; k < needed.size(); ++k) out.slot_nullable[k] |= scan.output_schema.GetColumn(needed[k]).nullable ? 1 : 0;
        return out;
    }

    // UNION ALL: each branch's last pipeline feeds whatever sink ends this one.
    // The other kinds group the branches' rows in a hash aggregate, all keys.
    // INTERSECT and EXCEPT count each side's copies of a row, then keep it,
    // or repeat it under ALL, by those counts; the counts ride on unread.
    InputLayout SetOperation(const SetOpPlanNode& node, const std::vector<uint32_t>& needed) {
        if (node.kind == SetOpKind::UNION && node.all) return Branches(node, needed, false);

        const uint32_t width = node.output_schema.GetColumnCount();
        std::vector<uint32_t> all(width);
        std::iota(all.begin(), all.end(), 0u);
        const bool tagged = node.kind != SetOpKind::UNION;
        std::array<std::vector<bool>, 2> sides;  // left, right: per column, whether a branch may give a NULL
        const InputLayout in = Branches(node, all, tagged, &sides);

        AggregateSpec spec;
        for (uint32_t c = 0; c < width; ++c) {
            spec.keys.push_back(CompiledExpr::Compile(BoundColumn(node.output_schema.GetColumn(c).name, c), in));
            spec.out_types.push_back(spec.keys.back()->Type());
            spec.key_nullable.push_back(in.slot_nullable[c]);
        }

        for (uint32_t t = 0; tagged && t < 2; ++t) {
            spec.funcs.push_back(Aggregate::Func::SUM_COUNTS);
            spec.args.push_back(CompiledExpr::Compile(BoundColumn(t == 0 ? "left" : "right", width + t), in));
            spec.arg_nullable.push_back(0);
            spec.out_types.push_back(AggregateOutputType(Aggregate::Func::SUM_COUNTS, spec.args.back().get()));
        }

        // Column c is slot c; under INTERSECT and EXCEPT the counts follow.
        InputLayout out;
        out.slot_of_column.resize(width);
        std::iota(out.slot_of_column.begin(), out.slot_of_column.end(), 0);
        out.slot_types = spec.out_types;
        out.slot_precision.assign(in.slot_precision.begin(), in.slot_precision.begin() + width);
        out.slot_nullable = spec.key_nullable;
        out.slot_precision.resize(out.slot_types.size(), 0);
        out.slot_nullable.resize(out.slot_types.size(), 0);
        // A row INTERSECT keeps is on both sides and one EXCEPT keeps is on the left, so a column
        // some branch fills with NULLs has none left when one of those sides has none.
        std::vector<uint32_t> no_nulls;
        for (uint32_t c = 0; tagged && c < width; ++c) {
            const bool may = node.kind == SetOpKind::INTERSECT ? sides[0][c] && sides[1][c] : sides[0][c];
            if (may || out.slot_nullable[c] == 0 || node.output_schema.GetColumn(c).nullable) continue;
            out.slot_nullable[c] = 0;
            no_nulls.push_back(c);
        }

        auto parts = MakeHashAggregate(std::move(spec));
        const size_t grouped = Close(Own(std::move(parts.first)), &node);
        SetSource(std::move(parts.second), tagged ? nullptr : &node);  // a tagged node's rows are what its last step hands up
        current_.pipeline.depends_on.push_back(grouped);
        if (!tagged) return out;

        InputLayout counted = out;
        counted.slot_of_column.push_back(static_cast<int>(width));
        counted.slot_of_column.push_back(static_cast<int>(width + 1));
        const auto left = [&] { return BoundRef("left", width); };
        const auto right = [&] { return BoundRef("right", width + 1); };
        if (!node.all) {
            // INTERSECT keeps a row both sides hold; EXCEPT one only the left holds.
            auto kept = Binary(BinaryOp::Op::AND, Binary(BinaryOp::Op::GT, left(), IntegerLiteral(0)), Binary(node.kind == SetOpKind::INTERSECT ? BinaryOp::Op::GT : BinaryOp::Op::EQ, right(), IntegerLiteral(0)));
            AddOperator(std::make_unique<FilterOperator>(CompiledExpr::Compile(*kept, counted)), &node);
            if (!no_nulls.empty()) AddOperator(std::make_unique<NoNullsLeftOperator>(std::move(no_nulls)), nullptr);
            return out;
        }

        // INTERSECT ALL emits a row min(left, right) times, EXCEPT ALL left - right times.
        std::unique_ptr<Expression> count;
        if (node.kind == SetOpKind::INTERSECT) {
            auto smaller = std::make_unique<CaseExpression>();
            smaller->when_clauses.emplace_back(Binary(BinaryOp::Op::LT, left(), right()), left());
            smaller->else_clause = right();
            count = std::move(smaller);
        } else {
            count = Binary(BinaryOp::Op::SUB, left(), right());
        }

        out.slot_types.resize(width);
        out.slot_precision.resize(width);
        out.slot_nullable.resize(width);
        auto repeat = std::make_unique<RepeatOperator>(CompiledExpr::Compile(*count, counted), out.slot_types);
        current_.expanding.push_back(repeat.get());
        AddOperator(std::move(repeat), &node);
        if (!no_nulls.empty()) AddOperator(std::make_unique<NoNullsLeftOperator>(std::move(no_nulls)), nullptr);
        return out;
    }

    // Builds each branch with `columns`, then converts each to one layout:
    // slot k holds columns[k] in the column's shared type (unless already so).
    // Tagged, each branch also hands two constant counts: 1, 0 left; 0, 1 right.
    // A branch's own LIMIT ends its pipeline in a buffer, stopping only that branch.
    // The last branch's pipeline is the one being built; the others feed first.
    // side_nulls, when asked for, gets which of `columns` each side may fill with NULLs.
    InputLayout Branches(const SetOpPlanNode& node, const std::vector<uint32_t>& columns, bool tagged, std::array<std::vector<bool>, 2>* side_nulls = nullptr) {
        assert(current_.pipeline.source == nullptr && current_.pipeline.depends_on.empty() && current_.feeders.empty() && "a set operation starts its own pipelines");
        std::vector<const PlanNode*> branches;
        std::vector<int> sides;
        CollectBranches(node, branches, sides);

        std::vector<Building> built;
        std::vector<InputLayout> layouts;
        for (const PlanNode* branch : branches) {
            InputLayout in = Build(*branch, columns);
            if (!current_.limits.empty()) in = EndLimits(std::move(in), columns);
            layouts.push_back(std::move(in));
            built.push_back(std::exchange(current_, Building{}));
        }

        const uint32_t width = node.output_schema.GetColumnCount();
        std::vector<const InputLayout*> each;
        for (const InputLayout& in : layouts) each.push_back(&in);
        std::vector<std::vector<std::unique_ptr<CompiledExpr>>> reads(branches.size());
        std::vector<bool> ready(branches.size(), !tagged);
        InputLayout out;
        out.slot_of_column.assign(width + (tagged ? 2 : 0), -1);
        if (side_nulls != nullptr) side_nulls->fill(std::vector<bool>(columns.size(), false));

        for (size_t k = 0; k < columns.size(); ++k) {
            const Column& column = node.output_schema.GetColumn(columns[k]);
            CommonColumn common = CompileCommonColumn(columns[k], each, column.type);
            uint8_t nullable = column.nullable ? 1 : 0;
            for (size_t b = 0; b < branches.size(); ++b) {
                const int slot = layouts[b].slot_of_column[columns[k]];
                ready[b] = ready[b] && slot == static_cast<int>(k) && layouts[b].slot_types[static_cast<size_t>(slot)] == common.type;
                nullable |= common.reads[b]->MayBeNull() ? 1 : 0;
                if (side_nulls != nullptr && common.reads[b]->MayBeNull()) (*side_nulls)[static_cast<size_t>(sides[b])][k] = true;
                reads[b].push_back(std::move(common.reads[b]));
            }
            out.slot_of_column[columns[k]] = static_cast<int>(k);
            out.slot_types.push_back(common.type);
            out.slot_precision.push_back(common.precision);
            out.slot_nullable.push_back(nullable);
        }

        for (uint32_t t = 0; tagged && t < 2; ++t) {
            out.slot_of_column[width + t] = static_cast<int>(out.slot_types.size());
            for (size_t b = 0; b < branches.size(); ++b) {
                const auto tag = IntegerLiteral(sides[b] == static_cast<int>(t) ? 1 : 0);
                reads[b].push_back(CompiledExpr::Compile(*tag, layouts[b]));
            }
            out.slot_types.push_back(reads[0].back()->Type());
            out.slot_precision.push_back(0);
            out.slot_nullable.push_back(0);
        }

        // Charged to nothing: a UNION ALL has no step of its own to charge.
        for (size_t b = 0; b < branches.size(); ++b) {
            if (ready[b]) continue;
            current_ = std::move(built[b]);
            AddOperator(std::make_unique<ProjectionOperator>(std::move(reads[b])), nullptr);
            built[b] = std::exchange(current_, Building{});
        }

        current_ = std::move(built.back());
        built.pop_back();
        std::vector<Building> feeders;
        for (Building& branch : built) {
            for (Building& feeder : branch.feeders) feeders.push_back(std::move(feeder));
            branch.feeders.clear();
            feeders.push_back(std::move(branch));
        }
        for (Building& feeder : current_.feeders) feeders.push_back(std::move(feeder));
        current_.feeders = std::move(feeders);
        return out;
    }

    // A watched limit below a join would cut the join's batches short,
    // and a join streams one pipeline. So a streaming side's limits, or a
    // UNION ALL's branches, end in a buffer that stops at the limits; the
    // join then reads it back.
    InputLayout EndLimits(InputLayout in, const std::vector<uint32_t>& columns) {
        if (current_.limits.empty() && current_.feeders.empty()) return in;
        const Buffer buffer = EndInBuffer(in, columns, nullptr);
        std::vector<uint32_t> all(columns.size());
        std::iota(all.begin(), all.end(), 0u);
        return ReadBuffer(buffer, columns, all, static_cast<uint32_t>(in.slot_of_column.size()), nullptr);
    }

    // Ends the pipeline being built in a new buffer of `columns` (each in layout `in`),
    // charged to node. The buffer watches the pipeline's limits, so it stops early.
    Buffer EndInBuffer(const InputLayout& in, const std::vector<uint32_t>& columns, const PlanNode* node) {
        Buffer buffer;
        MaterializeSpec spec;
        buffer.layout.slot_of_column.resize(columns.size());
        std::iota(buffer.layout.slot_of_column.begin(), buffer.layout.slot_of_column.end(), 0);

        for (size_t k = 0; k < columns.size(); ++k) {
            const uint32_t slot = SlotOf(in, columns[k]);
            spec.columns.push_back(slot);
            spec.types.push_back(in.slot_types[slot]);
            AddSlot(buffer.layout, static_cast<uint32_t>(k), in, slot);
        }

        auto sink = std::make_unique<MaterializeSink>(std::move(spec));
        CheckLimitsAboveExpanding();
        for (const LimitOperator* limit : current_.limits) sink->WatchLimit(&limit->Counter());
        buffer.sink = sink.get();
        buffer.pipeline = Close(Own(std::move(sink)), node);
        return buffer;
    }

    // Starts the pipeline being built from a reader of buffer columns `from`, which
    // hold the node's columns `columns` (width in all), as slots in that order.
    InputLayout ReadBuffer(const Buffer& buffer, const std::vector<uint32_t>& columns, const std::vector<uint32_t>& from, uint32_t width, const PlanNode* node) {
        InputLayout out;
        out.slot_of_column.assign(width, -1);
        for (size_t k = 0; k < columns.size(); ++k) AddSlot(out, columns[k], buffer.layout, from[k]);
        SetSource(buffer.sink->MakeReader(from), node);
        current_.pipeline.depends_on.push_back(buffer.pipeline);
        return out;
    }

    // The pipeline being built gets its one source, charged to node.
    // A node fused into the source (a filter, a limit)
    // gets the rows it hands up.
    void SetSource(std::unique_ptr<Source> source, const PlanNode* node, const PlanNode* fused = nullptr) {
        assert(current_.pipeline.source == nullptr && "a pipeline has one source");
        current_.pipeline.source = source.get();
        current_.pipeline.source_node = node;
        if (fused != nullptr) current_.pipeline.source_fused.push_back(fused);
        plan_.sources.push_back(std::move(source));
    }

    // Children are built first, so operators land in the order rows pass through them.
    // Feeders share the operator, so only filters, projections and limits may.
    void AddOperator(std::unique_ptr<Operator> op, const PlanNode* node) {
        assert((current_.feeders.empty() || dynamic_cast<const FilterOperator*>(op.get()) != nullptr || dynamic_cast<const ProjectionOperator*>(op.get()) != nullptr || dynamic_cast<const LimitOperator*>(op.get()) != nullptr) && "only a filter, a projection or a limit is shared by a UNION ALL's pipelines");
        for (Building& feeder : current_.feeders) {
            feeder.pipeline.operators.push_back(op.get());
            feeder.pipeline.operator_nodes.push_back(node);
        }
        current_.pipeline.operators.push_back(op.get());
        current_.pipeline.operator_nodes.push_back(node);
        plan_.operators.push_back(std::move(op));
    }

    // The plan owns every sink; returns it for a pipeline to point at.
    Sink* Own(std::unique_ptr<Sink> sink) {
        plan_.sinks.push_back(std::move(sink));
        return plan_.sinks.back().get();
    }

    // Ends a pipeline in sink, charged to node; returns its index in the plan.
    // Its feeders end in the same sink first, leaving Finalize to it.
    // Every pipeline it depends on was added before it, so the list stays in order.
    size_t Close(Building building, Sink* sink, const PlanNode* node) {
        for (Building& feeder : building.feeders) {
            feeder.pipeline.finalizes_sink = false;
            (void)Close(std::move(feeder), sink, node);
        }
        assert(building.pipeline.source != nullptr && "a pipeline needs a source");
        building.pipeline.sink = sink;
        building.pipeline.sink_node = node;
        plan_.pipelines.push_back(std::move(building.pipeline));
        return plan_.pipelines.size() - 1;
    }

    // Ends the pipeline being built and starts an empty one.
    size_t Close(Sink* sink, const PlanNode* node) { return Close(std::exchange(current_, Building{}), sink, node); }

    PhysicalPlan& plan_;
    QueryContext& ctx_;
    Building current_;
    std::vector<Buffer> buffers_;  // the Materialize nodes being compiled around here, innermost last
};

}  // namespace

// Two passes: every table checked, then the tree compiled.
PhysicalPlan CompilePlan(const PlanNode& root, QueryContext& ctx) {
    CheckTables(root, *ctx.catalog);
    PhysicalPlan plan;
    PlanCompiler(plan, ctx).CompileRoot(root);
    return plan;
}

}  // namespace shilmandb::parallel
