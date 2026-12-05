module session_program_lowering_impl
    use, intrinsic :: iso_c_binding, only: c_associated, c_char, c_double, &
        c_float, c_int, c_int8_t, c_int32_t, c_int64_t, c_loc, c_null_ptr, c_ptr
    use session_lowering_diagnostics, only: unsupported_feature_error
    use session_program_lowering_reject_text, only: normalized_base_type, &
        base_type_root, implicit_base_type, starts_with_word
    use ast_nodes_bounds, only: array_slice_node, array_bounds_node, &
        range_expression_node
    use ast_nodes_core, only: component_access_node, array_literal_node, &
        pointer_assignment_node, literal_node, &
        identifier_node, binary_op_node
    use ast_nodes_transfer, only: nullify_node, entry_node, goto_node, &
        pause_node, continue_node
    use ast_nodes_parallel, only: image_control_node, image_selector_node
    use ast_nodes_data, only: declaration_node, parameter_declaration_node, &
        derived_type_node, module_node, &
        type_binding_node, block_data_node
    use ast_nodes_legacy, only: common_block_node, enum_node
    use ast_nodes_io, only: open_statement_node, close_statement_node, &
        rewind_statement_node, io_implied_do_node, inquire_statement_node, &
        io_specifier_t
    use ast_nodes_misc, only: use_statement_node, interface_block_node, &
        module_procedure_node, &
        visibility_statement_node, data_statement_node, &
        complex_literal_node, comment_node, &
        namelist_statement_node, statement_function_node, &
        end_statement_node, intrinsic_statement_node
    use ast_nodes_conditional, only: select_type_node, select_rank_node, &
        rank_block_node
    use ast_nodes_associate, only: associate_node, association_t, &
        block_construct_node
    use ast_nodes_array, only: where_stmt_node, elsewhere_clause_t
    use fortfront_ast, only: assignment_node, ast_arena_t, &
        call_or_subscript_node, case_block_node, &
        case_range_node, &
        case_default_node, declaration_node, do_loop_node, &
        do_while_node, cycle_node, exit_node, function_def_node, &
        if_node, &
        parameter_declaration_node, &
        print_statement_node, program_node, read_statement_node, &
        module_node, &
        return_node, select_case_node, stop_node, &
        error_stop_node, &
        subroutine_def_node, write_statement_node, &
        allocate_statement_node, deallocate_statement_node, &
        where_node, forall_node, is_module_node, is_program_node
    use fortfront_compiler, only: get_subroutine_call_arg_indices, &
        get_subroutine_call_name, is_subroutine_call_statement, &
        is_binary_op, get_binary_op_info, &
        is_literal, get_literal_info, &
        is_identifier, get_identifier_name, &
        declaration_binding_t, resolve_name_at_node, get_scope_bindings, &
        resolve_identifier_binding, BINDING_DECLARATION, &
        BINDING_DUMMY_ARGUMENT, BINDING_FUNCTION_RESULT, &
        BINDING_NAMED_CONSTANT, ASSOCIATION_DIRECT, ASSOCIATION_HOST, &
        ASSOCIATION_USE, BINDING_ASSOCIATE_NAME, &
        get_alternate_return_label, get_return_selector, &
        is_alternate_return_dummy
    use frontend_compiler_queries, only: procedure_reassignment_call_query_t, &
        query_procedure_reassignment_call
    use ffc_runtime_link, only: ffc_runtime_link_input
    use ffc_polymorphic_descriptor, only: &
        POLYMORPHIC_DESCRIPTOR_DATA_OFFSET, &
        POLYMORPHIC_DESCRIPTOR_DECLARED_TYPE_OFFSET, &
        POLYMORPHIC_DESCRIPTOR_DYNAMIC_TYPE_OFFSET, &
        POLYMORPHIC_DESCRIPTOR_OWNERSHIP_OFFSET, &
        POLYMORPHIC_DESCRIPTOR_SIZE, POLYMORPHIC_OWNERSHIP_BORROWED, &
        POLYMORPHIC_OWNERSHIP_NONE, POLYMORPHIC_OWNERSHIP_OWNED, &
        POLYMORPHIC_TYPE_ID_NONE
    use liric_session_bindings, only: destroy, begin_i32_main, &
        liric_session_t, &
        begin_i32_function, begin_i64_function, begin_void_subroutine, &
        begin_typed_function, &
        begin_ptr_function, &
        emit_ret_i32_operand, emit_ret_i64_operand, emit_ret_ptr_operand, &
        emit_ret_void, &
        finish_function, finish_and_emit_exe, &
        finish_and_emit_exe_objects, emit_exe_objects, &
        emit_object_no_active_function, &
        finish_and_emit_object, emit_void_call, &
        emit_i32_call, emit_i64_call, emit_ptr_call, &
        emit_c_i32_call, emit_c_i64_call, emit_c_f32_call, emit_c_f64_call, &
        emit_c_void_call, emit_c_aggregate_call, &
        emit_i32_indirect_call, emit_f32_indirect_call, &
        emit_f64_indirect_call, &
        emit_void_indirect_call, &
        liric_session_create, lr_session_config_t, &
        i32_immediate, i32_vreg, f32_vreg, f64_vreg, global_operand, &
        lr_operand_desc_t, &
        lr_type_i32_s, lr_type_i8_s, lr_type_i16_s, lr_type_ptr_s, lr_type_i64_s, &
        lr_type_f32_s, lr_type_f64_s, lr_type_void_s, lr_type_struct_s, &
        lr_type_array_s, &
        lr_session_global, lr_session_intern, lr_session_param, &
        lr_session_emit, lr_inst_desc_t, lr_error_t, &
        clear_liric_error, status_ok, to_c_chars, &
        LR_OP_ADD, LR_OP_SREM, LR_OP_SDIV, LR_OP_SUB, &
        LR_OP_MUL, LR_OP_FADD, LR_OP_FMUL, LR_OP_FDIV, &
        LR_OP_AND, LR_OP_OR, LR_OP_XOR, &
        LR_OP_SHL, LR_OP_LSHR, LR_OP_KIND_IMM_I64, LR_OP_KIND_VREG, &
        LR_OP_KIND_GLOBAL, c_false, c_true
    use liric_session_memory_bindings, only: reserve_i32_vreg, i64_immediate, &
        ptr_vreg, i64_vreg, &
        emit_i32_binary, emit_i32_binary_into, &
        emit_i32_copy_to, emit_real_copy_to, emit_i64_copy_to, emit_i32_alloca, &
        emit_ptr_alloca, &
        emit_i32_load, emit_i32_store, &
        emit_i64_load, emit_ptr_load, &
        emit_i64_store, &
        emit_alloca_typed, emit_load_typed, emit_store_typed, &
        emit_i64_binary, emit_i64_alloca, &
        emit_alloca_bytes, emit_malloc, emit_calloc, &
        emit_free, emit_ptr_store, &
        emit_memcpy, emit_strnlen, emit_i64_load_at, emit_ptr_to_i64, &
        emit_i64_store_at, &
        emit_i32_array_alloca, &
        emit_i32_array_element_addr, &
        emit_ptr_array_alloca, &
        emit_ptr_array_element_addr, &
        emit_f32_array_alloca, &
        emit_f32_array_element_addr, &
        emit_f64_array_alloca, &
        emit_f64_array_element_addr, &
        emit_i64_array_alloca, &
        emit_i64_array_element_addr, &
        emit_i8_array_alloca, &
        emit_i8_array_element_addr, &
        emit_i16_array_alloca, &
        emit_i16_array_element_addr, &
        emit_ptr_offset, emit_ptr_offset_dyn, &
        emit_complex_value_load, emit_c_complex_call, &
        ptr_param, &
        i8_immediate, emit_i8_alloca, &
        emit_i8_load, emit_i8_store, emit_i8_binary, &
        i16_immediate, emit_i16_alloca, &
        emit_i16_load, emit_i16_store, emit_i16_binary
    use liric_session_control_bindings, only: create_liric_block, &
        emit_liric_br, &
        emit_liric_condbr, &
        emit_liric_f32_fcmp, &
        emit_liric_f64_fcmp, &
        emit_liric_i32_icmp, &
        emit_liric_i64_icmp, &
        emit_liric_i32_phi, &
        emit_liric_phi, &
        emit_liric_phi_n, &
        LR_FCMP_OGT, &
        LR_FCMP_OGE, &
        LR_FCMP_OLT, &
        LR_FCMP_OLE, &
        LR_FCMP_OEQ, &
        LR_FCMP_UNE, &
        LR_FCMP_UNO, &
        LR_CMP_SGE, &
        LR_CMP_SGT, &
        LR_CMP_SLE, &
        LR_CMP_SLT, &
        LR_CMP_NE, &
        LR_CMP_EQ, &
        set_liric_block
    use liric_session_format_bindings, only: LR_OP_FSUB, &
        prepare_liric_print_runtime, &
        create_printf_format_global, &
        printf_format_ptr, &
        create_type_info_global, create_pointer_table_global, &
        create_type_anchor_global
    use liric_session_real_print_bindings, only: synthesize_real8_printer, &
        synthesize_real4_printer, &
        synthesize_get_arg_helper, &
        emit_get_arg_call, emit_snprintf, &
        emit_sscanf, emit_scanf, &
        emit_fscanf, emit_fscanf_count, &
        emit_fprintf, emit_dprintf, &
        emit_getchar, emit_exit
    use liric_session_complex_print_bindings, only: synthesize_complex4_printer, &
        synthesize_complex8_printer, &
        emit_complex4_print_call, &
        emit_complex8_print_call
    use liric_session_io_bindings, only: emit_liric_f32_binary, &
        emit_liric_integer_to_f32, &
        emit_liric_i32_to_f32, &
        emit_liric_f32_to_i32, &
        emit_liric_f32_to_f64, &
        emit_liric_f64_to_f32, &
        emit_liric_print_f32, &
        emit_liric_print_f32_value, &
        emit_liric_f64_binary, &
        emit_liric_integer_to_f64, &
        emit_liric_i32_to_f64, &
        emit_liric_i1_to_i32, &
        emit_liric_f64_to_i32, &
        emit_liric_f64_to_i64, &
        emit_liric_char_byte_zext, &
        emit_liric_i32_to_i64, &
        emit_liric_i32_to_i8, &
        emit_liric_i32_to_i16, &
        emit_liric_i64_to_i32, &
        emit_liric_store_char_byte, &
        emit_liric_print_f64, &
        emit_liric_print_f64_value, &
        emit_liric_print_i32, &
        emit_liric_print_i32_value, &
        emit_liric_print_i64, &
        emit_liric_print_i64_value, &
        emit_liric_print_newline, &
        emit_liric_print_space, &
        emit_liric_print_string_operand, &
        emit_liric_print_string_operand_value, &
        emit_liric_print_string, &
        emit_liric_print_string_value, &
        emit_liric_write_string_operand, &
        liric_f32_immediate, &
        liric_f64_immediate, &
        materialize_liric_string, &
        emit_liric_i8_to_i32, &
        emit_liric_i16_to_i32, &
        emit_liric_print_i8, &
        emit_liric_print_i8_value, &
        emit_liric_print_i16, &
        emit_liric_print_i16_value
    use liric_session_procedure_bindings, only: begin_liric_f32_function, &
        emit_liric_f32_alloca, &
        emit_liric_f32_call, &
        emit_liric_f32_load, &
        emit_liric_f32_store, &
        begin_liric_f64_function, &
        emit_liric_f64_alloca, &
        emit_liric_f64_call, &
        emit_liric_f64_load, &
        emit_liric_f64_store
    use liric_session_timing_bindings, only: emit_cpu_time_value, &
        emit_system_clock_value, emit_random_number_value, emit_random_fill, &
        emit_random_seed_size, emit_random_seed_put, emit_random_seed_get, &
        emit_random_seed_default
    use session_lowering_ops, only: integer_compare_predicate, &
        integer_opcode, parse_i32_literal
    use session_array_expr_types, only: array_expr_plan_t, &
                                        array_expr_plans_conform, &
                                        ARRAY_EXPR_MAX_RANK
    use ffc_strings, only: set_empty
    use ast_arena_source_text, only: get_source_text
    use fortfront_compiler, only: implicit_type_of
    use fortfront_compiler, only: query_io_statement, io_statement_query_t, &
        query_resolved_type, resolved_type_query_t, &
        IO_STATEMENT_FORMAT, IO_STATEMENT_WRITE, IO_STATEMENT_READ
    use ast_base, only: LITERAL_STRING
    use ffc_fortfront_queries, only: node_exists, get_node_type_at, &
        get_type_for_node, mono_type_t, &
        TINT, TREAL, TCHAR, TLOGICAL, TARRAY, TCOMPLEX, TDOUBLE, TDERIVED, &
        get_program_body_info, get_module_body_info, &
        get_function_body_info, get_subroutine_body_info, &
        get_select_case_info, get_case_block_info, &
        get_case_default_body, get_case_range_info, &
        get_select_type_info, get_type_guard_info, &
        is_derived_type_node, is_declaration_node, &
        get_derived_type_name, get_derived_type_components, &
        get_declaration_var_name, get_declaration_type_name, &
        get_declaration_has_initializer, &
        get_declaration_initializer_index, &
        get_node_stmt_label, get_goto_label, &
        goto_is_computed, get_goto_label_list, &
        get_goto_selector_index
    use fortfront_utils, only: get_node_as_function_def, &
        get_node_as_program, &
        get_node_as_subroutine_def, &
        get_parent, get_node_line, get_node_column
    use ast_nodes_data, only: mixed_construct_container_node, &
        multi_unit_container_node, submodule_node
    use session_program_lowering_types, only: lowering_context_t, &
        loop_cycle_state_t, loop_branch_target_t, &
        branch_result_t, symbol_t, declaration_record_t, index_loop_t, &
        abi_mangle_identity, &
        array_section_info_t, &
        reduction_operand_t, &
        derived_type_info_t, &
        module_exports_t, &
        external_procedure_t, &
        lazy_specialization_t, &
        generic_interface_t, &
        operator_interface_t, &
        MAX_PROC_ARGS, &
        ARG_INTENT_NONE, ARG_INTENT_IN, ARG_INTENT_OUT, ARG_INTENT_INOUT, &
        MAX_GENERIC_SPECIFICS, &
        MODVAR_OK, MODVAR_UNSUPPORTED, &
        common_slot_t, COMMON_MAX_SLOTS, &
        EQUIV_MAX_MEMBERS, equiv_member_t, &
        ARRAY_MAX_RANK, &
        ALLOC_DESCRIPTOR_BYTES, &
        namelist_group_t, &
        statement_function_t, &
        MAX_STMT_FN_ARGS, &
        MAX_NAMELIST_MEMBERS, &
        NAMELIST_NAME_BUFFER, NAMELIST_VALUE_BUFFER, &
        NAMELIST_IOSTAT_END, NAMELIST_IOSTAT_BAD, &
        SCALAR_REAL_NONE, VALUE_I8, VALUE_I16, VALUE_I32, VALUE_I64, &
        VALUE_F32, VALUE_F64, &
        VALUE_C4, VALUE_C8, &
        VALUE_LOGICAL, VALUE_CHARACTER, &
        VALUE_DERIVED, &
        VALUE_DEFERRED_CHARACTER_RESULT, &
        VALUE_SUBROUTINE, VALUE_C_PTR, &
        VALUE_CLASS_STAR, VALUE_PROC_PTR, &
        VALUE_ARRAY_RESULT, &
        VALUE_ALLOC_ARRAY_RESULT, VALUE_DATA_PTR_RESULT, &
        TYPE_ID_INTEGER, TYPE_ID_REAL, TYPE_ID_REAL4, &
        TYPE_ID_LOGICAL, &
        CMP_CLASS_UNKNOWN, CMP_CLASS_NUMERIC, &
        CMP_CLASS_CHAR, CMP_CLASS_LOGICAL, &
        CTOR_TYPE_UNKNOWN, CTOR_TYPE_INTEGER, &
        CTOR_TYPE_REAL, CTOR_TYPE_LOGICAL, CTOR_TYPE_CHAR, &
        I32_INTRINSIC_NONE, &
        I32_INTRINSIC_ABS, I32_INTRINSIC_MIN, &
        I32_INTRINSIC_MAX, I32_INTRINSIC_MOD, &
        I32_INTRINSIC_IAND, I32_INTRINSIC_IOR, &
        I32_INTRINSIC_IEOR, I32_INTRINSIC_NOT, &
        I32_INTRINSIC_ISHFT, &
        I32_INTRINSIC_ISHFTC, &
        I32_INTRINSIC_SIGN, &
        I32_INTRINSIC_INT, I32_INTRINSIC_NINT, &
        I32_INTRINSIC_FLOOR, &
        I32_INTRINSIC_CEILING, &
        I32_INTRINSIC_MATMUL, &
        I32_INTRINSIC_TRANSPOSE, &
        I32_INTRINSIC_DOT_PRODUCT, &
        I32_INTRINSIC_RESHAPE, &
        I32_INTRINSIC_SELECTED_INT_KIND, &
        I32_INTRINSIC_SELECTED_REAL_KIND, &
        I32_INTRINSIC_MODULO, &
        I32_INTRINSIC_DIM, &
        I32_INTRINSIC_IABS, &
        I32_INTRINSIC_IBITS, &
        I32_INTRINSIC_IBSET, &
        I32_INTRINSIC_IBCLR, &
        I32_INTRINSIC_BIT_SIZE, I32_INTRINSIC_BIT_MODEL, &
        F64_INTRINSIC_SIGN, &
        F64_INTRINSIC_SQRT, F64_INTRINSIC_EXP, &
        F64_INTRINSIC_LOG, F64_INTRINSIC_SIN, &
        F64_INTRINSIC_COS, F64_INTRINSIC_TAN, &
        F64_INTRINSIC_ATAN, F64_INTRINSIC_ATAN2, &
        F64_INTRINSIC_ASIN, F64_INTRINSIC_ACOS, &
        F64_INTRINSIC_SINH, F64_INTRINSIC_COSH, &
        F64_INTRINSIC_TANH, F64_INTRINSIC_ASINH, &
        F64_INTRINSIC_ACOSH, F64_INTRINSIC_ATANH, &
        F64_INTRINSIC_LOG10, F64_INTRINSIC_ERF, &
        F64_INTRINSIC_ERFC, F64_INTRINSIC_GAMMA, &
        F64_INTRINSIC_LOG_GAMMA, &
        F64_INTRINSIC_HYPOT, F64_INTRINSIC_MOD, F64_INTRINSIC_MODULO, &
        F64_INTRINSIC_AINT, &
        F64_INTRINSIC_ANINT, F64_INTRINSIC_REAL_MODEL, &
        F64_INTRINSIC_NONE, F64_INTRINSIC_ABS, &
        F64_INTRINSIC_MIN, F64_INTRINSIC_MAX, &
        F64_INTRINSIC_REAL, I32_INTRINSIC_NAMES, &
        I32_INTRINSIC_IDS, F64_INTRINSIC_NAMES, &
        F64_INTRINSIC_IDS
    use ffc_module_artefact, only: module_info_t, fmod_parameter_t, &
        fmod_component_t, fmod_derived_type_t, &
        fmod_variable_t, fmod_procedure_t, fmod_generic_t, &
        write_fmod, read_fmod, parse_strict_integer, parse_strict_int64, &
        FMOD_SCHEMA_VERSION
    use session_program_lowering_fmod, only: integer_token, scalar_kind_token, &
        value_kind_of_token
    use session_program_lowering_scalar_kind, only: real_value_kind_of, &
        wider_real_kind, real_kind_from_kind_number
    use ffc_array_descriptor, only: ARRAY_DESCRIPTOR_BYTES, &
        ARRAY_DESCRIPTOR_ELEMENT_SIZE_OFFSET, &
        ARRAY_DESCRIPTOR_ELEMENT_TYPE_OFFSET, ARRAY_DESCRIPTOR_RANK_OFFSET, &
        ARRAY_DESCRIPTOR_FLAGS_OFFSET, ARRAY_DESCRIPTOR_RESERVED_OFFSET, &
        ARRAY_DESCRIPTOR_DIM_OFFSET, ARRAY_DIMENSION_BYTES, &
        ARRAY_DIMENSION_LOWER_OFFSET, ARRAY_DIMENSION_EXTENT_OFFSET, &
        ARRAY_DIMENSION_STRIDE_OFFSET, ARRAY_FLAG_ALLOCATED, &
        ARRAY_FLAG_ASSOCIATED, ARRAY_FLAG_CONTIGUOUS, ARRAY_FLAG_OWNS_DATA, &
        ARRAY_ELEMENT_INTEGER, &
        ARRAY_ELEMENT_REAL, ARRAY_ELEMENT_LOGICAL, ARRAY_ELEMENT_COMPLEX, &
        ARRAY_ELEMENT_CHARACTER, ARRAY_ELEMENT_DERIVED
    use ffc_character_descriptor, only: CHARACTER_STORAGE_STATIC, &
        CHARACTER_STORAGE_STACK, CHARACTER_STORAGE_OWNED
    implicit none
    private
    public :: lower_program_to_liric_exe
    public :: lower_program_to_liric_object
    public :: link_objects_to_liric_exe

    ! Procedures shared with descendant implementation units. GCC 14 gives a
    ! private ancestor procedure local linkage even when a submodule calls it.
    ! Keep this implementation API explicit; session_program_lowering is the
    ! public facade and exports only the two compiler entry points above.
    public :: declaration_names_procedure, define_declared_class_star_symbol
    public :: emit_call_with_optional_padding
    public :: emit_error_stop_banner, emit_stop_banner
    public :: grow_derived_types, grow_function_names, grow_module_exports
    public :: is_logical_connective, lower_assignment, lower_i32_assigned_value
    public :: lower_character_initializer, lower_declaration
    public :: lower_error_stop, lower_function_return
    public :: lower_parameter_declaration, lower_scalar_initializer
    public :: lower_stop, lower_subroutine_call
    public :: register_declaration_bindings, unwrap_intrinsic_arg
    public :: alloc_array_result_call_info, array_access_value_kind
    public :: bind_c_name, call_argument_kinds, call_argument_ranks
    public :: callee_dummy_is_array, callee_dummy_value_kind
    public :: char_expr_operands, collect_param_names
    public :: materialize_character_print_view
    public :: component_element_access_kind, component_slot_width
    public :: declaration_declares_name, declaration_index_for_name
    public :: declaration_is_assumed_rank, declaration_is_assumed_shape
    public :: declaration_is_bare_dimension
    public :: declaration_named, declaration_value_kind
    public :: derived_component_access_kind, dim_is_assumed_shape
    public :: dim_is_assumed_size, dummy_explicit_element_count
    public :: emit_array_literal_print_items, emit_array_section_print_items
    public :: emit_io_implied_do_print_items, emit_whole_array_print_items
    public :: eval_i32_constant, external_procedure_index, f64_intrinsic_id
    public :: find_derived_type, find_derived_type_identity, &
        find_module_in_arena, find_symbol_compat
    public :: flatten_constructor_elements, fold_scoped_i32_name
    public :: generic_call_return_kind, grow_symbols
    public :: interface_body_procedure_name, intrinsic_real_conversion_args
    public :: is_alloc_array_result_call, is_char_expr_call
    public :: is_character_concat, is_character_operand
    public :: is_character_substring, is_complex_component_extract
    public :: is_complex_valued, complex_value_kind, is_scalar_complex_intrinsic, is_contained_deferred_char_function
    public :: is_contained_f32_function, is_contained_f64_function
    public :: is_contained_function_reference
    public :: is_allocatable_element_ref, is_declared_array_element_ref
    public :: is_equivalence_text
    public :: kind_of_literal, lower_f32_expression, lower_f64_expression
    public :: lower_i32_expression, lower_logical_expression
    public :: lower_print_expression_value, lower_print_logical_value
    public :: lowercase_text, module_procedure_mangled
    public :: module_symbol_is_private, param_at_is_character
    public :: param_at_value_kind, parameter_name, parse_equivalence_group
    public :: parse_i32_constant, procedure_has_nested_contains
    public :: reduction_arg_extent, reduction_expression_has_kind
    public :: reduction_expression_is_abs_call, resolve_symbol_at_node
    public :: same_name, split_csv, transfer_operand_kind
    public :: type_name_value_kind, use_only_wants, value_kind_number
    public :: alloc_desc_dim_offset, emit_alloc_desc_header
    public :: emit_alloc_desc_flags, emit_alloc_desc_set_dim
    public :: emit_alloc_desc_load_lower, emit_alloc_desc_load_extent
    public :: emit_alloc_desc_load_upper, emit_alloc_desc_allocate_shape
    public :: emit_alloc_desc_clear
    public :: allocatable_elem_size, assumed_shape_element_type
    public :: store_descriptor_i32
    public :: check_constant_initialization_exprs, check_scope_const_inits
    public :: check_async_specifiers, bare_name_const_reason
    public :: const_expr_reason, call_const_reason
    public :: identifier_const_reason, shape_inquiry_reason
    public :: arena_has_function_def_named
    public :: collect_inferred_symbols, collect_explicit_decl_names
    public :: collect_module_export_names, mark_explicit_declarations
    public :: name_is_explicitly_declared, add_explicit_decl_name
    public :: try_seed_inferred_symbol, inferred_type_to_value_kind
    ! Additional helpers referenced by descendants extracted after the initial
    ! GCC-14 visibility pass above.  Keep these explicit so gfortran-14 emits
    ! externally linkable definitions instead of local symbols.
    public :: append_storage_name, arena_proc_param_count
    public :: array_ctor_literal_class, array_ctor_typespec_class
    public :: assign_i32_to_symbol, char_length_operands, cmp_class_name
    public :: declared_type_of_name, define_symbol, dummy_signature
    public :: define_i32_symbol
    public :: define_declared_character_symbol, parse_character_length
    public :: is_character_type_name
    public :: expression_value_kind, ffc_unit_global_name
    public :: file_unit_pseudo_name, identifier_name, identifier_name_at
    public :: inquiry_arg_real_kind, io_control_value
    public :: is_boz_literal_text, is_character_array_element
    public :: is_character_literal, is_fortran_identifier_char
    public :: is_integer_text, is_logical_literal
    public :: is_real_array_reduction, is_real_dot_product
    public :: is_real_inquiry_intrinsic, is_real_literal
    public :: iso_c_binding_kind_value, iso_fortran_env_kind_value
    public :: leading_identifier, literal_is_f64
    public :: lower_i16_expression, lower_i64_expression
    public :: lower_i8_expression, node_is_boz_literal
    public :: normalize_format_body, procedure_def_name, ptr_plus_i32
    public :: real_conversion_intrinsic, real_conversion_kind_is_f64
    public :: real_intrinsic_is_f64, reject_constant_substring_overrun
    public :: runtime_local_array_kind_ok, scalar_real_expr_kind
    public :: storage_name_listed, storage_source_lines
    public :: strip_data_source_comment, strip_line_comment
    public :: strip_literal_quotes, try_const_int64
    public :: get_unit_body_indices, module_declaration_var_names
    public :: lazy_defaults_active
    public :: load_array_linear_element, store_array_linear_element
    public :: null_ptr_operand, define_c_ptr_symbol
    public :: call_or_subscript_arg_indices, is_named_call
    public :: lower_c_ptr_expression, lower_c_loc
    public :: c_f_pointer_shape_extents, associate_c_f_pointer_array
    public :: lower_c_associated, lower_c_f_pointer
    public :: make_reference_argument
    public :: lower_transfer_intrinsic, lower_transfer_source_element
    public :: transfer_array_source_symbol, transfer_operand_bytes
    public :: transfer_kind_bytes, transfer_pair_supported
    public :: transfer_alloca, transfer_store, transfer_load
    public :: lower_transfer_array_assignment
    public :: lower_i32_pow, lower_i32_call, lower_storage_size_intrinsic
    public :: lower_kind_intrinsic, lower_i32_array_element
    public :: lower_i1_condition
    public :: select_value
    public :: lower_do_loop, lower_statement_list
    public :: lower_counted_loop
    public :: push_storage_scope, pop_storage_scope
    public :: lower_associate, bind_associate_name
    public :: lower_forall, prepare_forall_snapshot, clear_forall_snapshot
    public :: lower_forall_level, lower_forall_body, lower_forall_masked_body
    public :: lower_where_stmt, lower_where_construct, lower_where_mask_element
    public :: lower_elementwise_scalar_operand, is_elemental_real_call
    public :: lower_elementwise_elemental_call, is_elemental_user_call
    public :: lower_elementwise_user_call
    public :: lower_elementwise_type_bound_user_call
    public :: is_elemental_minmax_call, lower_elementwise_minmax_call
    ! WHERE's typed descendant also uses these host-side array, elemental, and
    ! polymorphic helpers.  Export them so GCC cold submodule links cannot
    ! resolve private ancestor definitions as local-only symbols.
    public :: lower_array_elementwise_value, build_array_expression
    public :: cached_array_expression_symbol, is_elementwise_array_operand
    public :: character_array_symbol_element_operands
    public :: class_dummy_declared_type_index, emit_class_scalar_descriptor
    public :: total_component_slots, class_receiver_dispatches_dynamically
    public :: class_dispatch_callee, contained_elemental_signature
    public :: method_call_info
    ! Keep ancestor helpers used by descendants externally visible during
    ! release optimization, including on older GFortran submodule builds.
    public :: emit_array_value_load, create_array_expression_temp
    public :: emit_array_expression_assignment
    public :: fill_spaces, set_character_storage, materialize_character_view
    public :: is_character_io_spec, io_spec_upper
    public :: emit_formatted_character_array_expression
    public :: bind_io_implied_do_var, release_io_implied_do_var
    public :: runtime_reduction_accumulator_slot, runtime_reduction_accumulate
    public :: runtime_sum_result, eval_kind_inquiry_constant
    public :: is_implied_do_constructor, select_type_component_selector, has_bind_c
    public :: lower_select_case, lower_select_type, lower_select_type_default
    public :: lower_select_rank, allocate_targets_class_star
    public :: lower_class_star_allocate
    public :: snapshot_symbols, restore_symbols, capture_select_result
    public :: finish_select_merge
    public :: select_type_capture_arm, select_type_guard_body
    public :: select_type_selector_is_runtime_polymorphic
    public :: select_type_selector_is_monomorphic
    public :: lower_select_type_runtime, lower_select_type_derived
    public :: char_equals, char_compare
    public :: materialize_scalar_symbol, associate_selector_is_array
    public :: associate_symbol_slot, bind_associate_array_section
    public :: bind_associate_component, bind_associate_alloc_array_component
    public :: attach_symbol_binding, find_symbol_for_binding
    public :: describe_array_section, array_section_source_linear_index
    public :: array_section_total_elements, lower_expression_by_kind
    public :: store_reference_value, component_access_is_alloc_array
    public :: component_base_type_index, find_derived_component, component_kind
    public :: lower_derived_component_address
    public :: body_has_statement_labels, is_executable_body_node
    public :: lower_labeled_program_body, lower_declaration_region_node
    public :: promote_scalars_to_memory, build_label_table, find_label_block
    public :: lower_labeled_executables, lower_goto, lower_computed_goto
    public :: lower_procedure_body
    public :: is_internal_procedure_entry, lower_statement
    public :: call_emit_name, copy_back_reference_args, eval_kind_of_arg
    public :: degeneric_call_name, fold_named_constant_at_node
    public :: integer_opcode
    ! Loop helpers referenced by the typed DO WHILE descendant.  These remain
    ! part of the ancestor implementation API so GCC emits linkable symbols
    ! for cold submodule builds instead of private local definitions.
    public :: collect_carried_symbols, reserve_backedge_value
    public :: prepare_carried_entry_value
    public :: carried_backedge_operand, emit_carried_phi, emit_carried_copy
    public :: begin_loop_exit_tracking, end_loop_exit_tracking
    public :: merge_loop_exit_values
    public :: begin_loop_cycle_tracking, end_loop_cycle_tracking
    public :: record_loop_cycle, merge_loop_cycle_values, is_carried_kind
    public :: is_contained_i32_function, is_proc_pointer_call
    public :: resolve_proc_pointer_callee_name
    public :: is_statement_function_call, is_type_bound_method_call
    public :: lower_array_locate_intrinsic, lower_array_reduction_intrinsic
    public :: lower_array_size_intrinsic, lower_command_argument_count
    public :: lower_derived_component_element_load, lower_external_i32_call
    public :: lower_derived_component_load
    public :: lower_i32_array_element_address, lower_i32_dot_product_intrinsic
    public :: lower_int_intrinsic_call, lower_i32_legacy_minmax_call
    public :: i32_intrinsic_id
    public :: lower_i32_len_intrinsic, lower_i32_len_trim_intrinsic
    public :: lower_i32_proc_ptr_call, lower_iachar_intrinsic
    public :: lower_index_intrinsic, lower_lbound_intrinsic
    public :: lower_rank_intrinsic
    public :: lower_comparison_mask_element, lower_repeat_deferred
    public :: lower_f32_real_conversion, lower_f64_real_conversion
    public :: lower_logical_array_all_intrinsic
    public :: lower_logical_array_any_intrinsic
    public :: lower_logical_array_count_intrinsic, lower_method_call_i32
    public :: lower_method_call_value
    public :: lower_module_proc_i32_call, lower_overloaded_operator
    public :: lower_scan_intrinsic, lower_statement_function_call
    public :: lower_ubound_intrinsic
    public :: lower_verify_intrinsic, overloaded_operator_slot
    public :: is_logical_reduction_call, real_compare_predicate
    public :: resolve_comparison_mask, try_alloc_component_mask_reduction
    public :: parse_i32_literal, prepare_reference_args
    public :: reject_monomorphized_call, set_empty
    ! Reduction-expression submodule calls these host lowering helpers.  Keep
    ! them externally linkable on GCC 14, where private ancestor procedures can
    ! otherwise receive local linkage in a cold submodule build.
    public :: alloc_array_result_info, alloc_array_result_static_size
    public :: allocatable_descriptor_extent_i32, emit_allocatable_element_load
    public :: enter_liric_block, load_array_element_at_operand
    public :: ensure_array_shapes_match, lower_array_section_element_from_info
    public :: real_opcode, reduction_combine, reduction_identity
    public :: reduction_is_mask_valued, reduction_operation
    ! Intrinsic-extra, complex, select, and associate submodules call these
    ! host lowering helpers.  Keep them externally linkable on GCC 14, where
    ! private ancestor procedures can otherwise receive local linkage in a
    ! cold submodule build.
    public :: alloc_array_component_descriptor, complex_array_element_addresses
    public :: component_alloc_rank_at, contained_array_result_info
    public :: contained_function_kind, derived_component_access_kind_at
    public :: emit_or_add1, is_integer_operand, load_alloc_component_element
    public :: load_complex_array_element, lower_external_complex_call
    public :: lower_f32_intrinsic_arg, lower_f64_intrinsic_arg
    public :: lower_runtime_reduction, require_intrinsic_arg_count
    public :: resolve_assumed_rank, try_array_mask_reduction
    public :: try_general_mask_reduction
    public :: unsupported_array_subscript, unsupported_intrinsic_error
    public :: unsupported_feature_error
    ! Storage classes of the canonical character descriptor, widened to the
    ! i64 immediate width the lowering emits with. They are derived from
    ! ffc_character_descriptor so the emitted descriptors and the host-side
    ! descriptor helpers cannot drift apart.
    integer(c_int64_t), parameter :: LOWERING_CHARACTER_STORAGE_STATIC = &
        int(CHARACTER_STORAGE_STATIC, c_int64_t)
    integer(c_int64_t), parameter :: LOWERING_CHARACTER_STORAGE_STACK = &
        int(CHARACTER_STORAGE_STACK, c_int64_t)
    integer(c_int64_t), parameter :: LOWERING_CHARACTER_STORAGE_OWNED = &
        int(CHARACTER_STORAGE_OWNED, c_int64_t)

    ! Passed as emit_concat_copies' dest_len when the destination has no
    ! declared width to clamp to, which is every deferred-length destination.
    integer, parameter :: CONCAT_NO_CLAMP = -1

    ! Reduction kinds for dim-wise whole-array reductions (sum/product/count/
    ! any/all along one dimension). See lower_dim_reduction_assignment.
    ! An argument-less call still goes through prepare_reference_args so that
    ! callee diagnostics (a dummy procedure with no body in this unit) apply
    ! whether or not actual arguments are present (#576).
    integer, parameter :: NO_ACTUAL_ARGS(0) = [integer ::]

    integer, parameter :: DIM_REDUCE_SUM = 1
    integer, parameter :: DIM_REDUCE_PROD = 2
    integer, parameter :: DIM_REDUCE_COUNT = 3
    integer, parameter :: DIM_REDUCE_ANY = 4
    integer, parameter :: DIM_REDUCE_ALL = 5
    integer, parameter :: DIM_REDUCE_NORM2 = 6
    integer, parameter :: DIM_REDUCE_MIN = 7
    integer, parameter :: DIM_REDUCE_MAX = 8

    ! Pull-based cursor over a DATA value list. A scalar value yields once; an
    ! implied-do value (e.g. (i*1.0, i=1,2)) unrolls its inner expression,
    ! binding the control variable before each is handed to the consumer.
    type :: data_value_cursor_t
        integer :: vpos = 0 ! index into value_indices
        integer :: count = 0 ! values remaining in active implied-do
        integer :: var_sym = 0 ! control symbol of active implied-do
        integer :: cur = 0 ! current control value
        integer :: step = 1
        integer :: inner = 0 ! single inner value expression index
    end type data_value_cursor_t

    ! Body of the reusable counted-loop scaffold. lower_counted_loop owns the
    ! header/body/latch/exit blocks and the induction phi, the body fills the
    ! body block. A typed body replaces an internal procedure argument, whose
    ! host access made gfortran emit stack trampolines and an executable stack.
    type, abstract :: counted_loop_body_t
    contains
        procedure(counted_loop_body_emit_i), deferred :: emit
    end type counted_loop_body_t
    abstract interface
        recursive subroutine counted_loop_body_emit_i(this, arena, context, &
                terminated, error_msg)
            import :: counted_loop_body_t, ast_arena_t, lowering_context_t
            class(counted_loop_body_t), intent(in) :: this
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: terminated
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine counted_loop_body_emit_i
    end interface
    type, extends(counted_loop_body_t) :: do_loop_body_t
        integer, allocatable :: body_indices(:)
    contains
        procedure :: emit => emit_do_loop_body
    end type do_loop_body_t
    type, extends(counted_loop_body_t) :: forall_level_body_t
        type(forall_node) :: node
        integer :: level = 0
    contains
        procedure :: emit => emit_forall_level_body
    end type forall_level_body_t
    interface
        recursive module subroutine emit_do_loop_body(this, arena, context, &
                terminated, error_msg)
            class(do_loop_body_t), intent(in) :: this
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: terminated
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_do_loop_body
        recursive module subroutine emit_forall_level_body(this, arena, context, &
                terminated, error_msg)
            class(forall_level_body_t), intent(in) :: this
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: terminated
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_forall_level_body
    end interface
    ! Complex expression, component, and print lowering lives in a typed
    ! descendant.  Keep every entry point explicit: host-side expression,
    ! intrinsic, array, and print paths call several mutually-recursive
    ! helpers, and a cold submodule build must resolve those symbols without
    ! textual include association.
    public :: lower_c4_assignment, lower_c8_assignment
    public :: eval_c4_rhs, eval_c8_rhs
    public :: lower_complex_component_access_load
    public :: complex_component_kind, lower_complex_component_conversion
    public :: lower_print_complex4, lower_print_complex8
    public :: is_contained_complex_function, lower_print_complex_result_call
    public :: lower_print_array_result_call
    interface
        module subroutine lower_c4_assignment(arena, rhs_index, sym_idx, &
                                              context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: rhs_index, sym_idx
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c4_assignment
        module subroutine lower_c8_assignment(arena, rhs_index, sym_idx, &
                                              context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: rhs_index, sym_idx
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c8_assignment
        recursive module function is_complex_valued(arena, node_index, context) &
                result(is_c)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_c
        end function is_complex_valued
        recursive module function complex_value_kind(arena, node_index, &
                                                     context) result(vk)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer :: vk
        end function complex_value_kind
        module function is_scalar_complex_intrinsic(arena, node, node_index, &
                                                    context) result(is_c)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_c
        end function is_scalar_complex_intrinsic
        recursive module subroutine eval_c4_rhs(arena, rhs_index, context, &
                                                re_val, im_val, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: rhs_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: re_val, im_val
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_c4_rhs
        recursive module subroutine eval_c8_rhs(arena, rhs_index, context, &
                                                re_val, im_val, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: rhs_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: re_val, im_val
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_c8_rhs
        module subroutine complex_binary_op(arena, node_index, op, left, right, &
                                            opc, line, col, kind_tag, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: op
            integer, intent(out) :: left, right, opc, line, col
            character(len=*), intent(in) :: kind_tag
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine complex_binary_op
        module subroutine complex_combine_c4(context, op, opc, ar, ai, br, bi, &
                                             re_val, im_val, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: op
            integer, intent(in) :: opc
            type(lr_operand_desc_t), intent(in) :: ar, ai, br, bi
            type(lr_operand_desc_t), intent(out) :: re_val, im_val
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine complex_combine_c4
        module subroutine complex_combine_c8(context, op, opc, ar, ai, br, bi, &
                                             re_val, im_val, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: op
            integer, intent(in) :: opc
            type(lr_operand_desc_t), intent(in) :: ar, ai, br, bi
            type(lr_operand_desc_t), intent(out) :: re_val, im_val
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine complex_combine_c8
        module function complex_component_kind(arena, node, context) result(kind)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer :: kind
        end function complex_component_kind
        module function is_complex_component_extract(arena, node, context, &
                                                      want_kind) result(matches)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: want_kind
            logical :: matches
        end function is_complex_component_extract
        module subroutine lower_complex_component_conversion(arena, node, context, &
                                                             want_kind, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: want_kind
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_complex_component_conversion
        module subroutine lower_complex_component_access_load(arena, comp_node, &
                                                              context, want_f32, &
                                                              value, matched, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: comp_node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: want_f32
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: matched
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_complex_component_access_load
        module subroutine try_lower_complex_component_write(arena, node, target, &
                                                            context, handled, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(component_access_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_lower_complex_component_write
        module subroutine lower_print_complex4(sym_idx, context, error_msg)
            integer, intent(in) :: sym_idx
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_complex4
        module function is_contained_complex_function(context, name) result(is_c)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            logical :: is_c
        end function is_contained_complex_function
        module subroutine lower_print_complex_result_call(arena, node_index, &
                                                           context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_complex_result_call
        module subroutine lower_print_array_result_call(arena, node_index, &
                                                         context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_array_result_call
        module subroutine lower_print_complex8(sym_idx, context, error_msg)
            integer, intent(in) :: sym_idx
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_complex8
    end interface
    interface
        module subroutine lower_print(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(print_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print
        module subroutine parse_single_edit_descriptor(spec, kind_char, printf_fmt, &
                error_msg)
            character(len=*), intent(in) :: spec
            character, intent(out) :: kind_char
            character(len=:), allocatable, intent(out) :: printf_fmt
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine parse_single_edit_descriptor
        module subroutine skip_dot_modifier(format_body, pos)
            character(len=*), intent(in) :: format_body
            integer, intent(inout) :: pos
        end subroutine skip_dot_modifier
        module function ffc_unit_global_name(context, kind_tag, counter) result(name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: kind_tag
            integer, intent(in) :: counter
            character(len=:), allocatable :: name
        end function ffc_unit_global_name
        module subroutine read_decimal_value(digits, value, error_msg)
            character(len=*), intent(in) :: digits
            integer, intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine read_decimal_value
        module subroutine parse_decimal_digits(text, pos, digits)
            character(len=*), intent(in) :: text
            integer, intent(inout) :: pos
            character(len=:), allocatable, intent(out) :: digits
        end subroutine parse_decimal_digits
        module subroutine expand_format_groups(format_body, expanded, &
                                               error_msg)
            character(len=*), intent(in) :: format_body
            character(len=:), allocatable, intent(out) :: expanded
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine expand_format_groups
        module subroutine skip_format_separators(text, pos)
            character(len=*), intent(in) :: text
            integer, intent(inout) :: pos
        end subroutine skip_format_separators
        module subroutine normalize_format_body(spec, body)
            character(len=*), intent(in) :: spec
            character(len=:), allocatable, intent(out) :: body
        end subroutine normalize_format_body
        module subroutine lower_boz_descriptor(arena, node, context, format_body, &
                pos, kind_char, repeat_count, item_index, exhausted, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(print_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: format_body
            integer, intent(inout) :: pos, item_index
            character, intent(in) :: kind_char
            integer, intent(in) :: repeat_count
            logical, intent(out) :: exhausted
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_boz_descriptor
        module subroutine lower_boz_item(arena, node_index, context, radix, &
                width, min_digits, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index, radix, width, min_digits
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_boz_item
        module function char_print_item(arena, node_index, context) result( &
                is_char)
            logical :: is_char
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function char_print_item
    end interface
    interface
        module function iso_c_binding_kind_value(name, value) result(found)
            logical :: found
            character(len=*), intent(in) :: name
            integer(c_int64_t), intent(out) :: value
        end function iso_c_binding_kind_value
        module function iso_fortran_env_kind_value(name, value) result(found)
            logical :: found
            character(len=*), intent(in) :: name
            integer(c_int64_t), intent(out) :: value
        end function iso_fortran_env_kind_value
        module subroutine integer_literal_kind_number(text, k, error_msg)
            character(len=*), intent(in) :: text
            integer(c_int64_t), intent(out) :: k
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine integer_literal_kind_number
        module subroutine eval_min_max_constant(arena, node, context, want_max, &
                                                constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical, intent(in) :: want_max
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_min_max_constant
        module subroutine eval_int_constant(arena, node, context, constant_value, &
                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_int_constant
        module subroutine constant_arg_kind_number(arena, context, arg_index, k, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: arg_index
            integer(c_int64_t), intent(out) :: k
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine constant_arg_kind_number
        module subroutine eval_huge_constant(arena, node, context, constant_value, &
                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_huge_constant
        module subroutine eval_precision_constant(arena, node, context, &
                                                   constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_precision_constant
        module subroutine eval_bit_size_constant(arena, node, context, &
                                                  constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_bit_size_constant
        module subroutine eval_range_constant(arena, node, context, constant_value, &
                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_range_constant
        module subroutine eval_selected_char_kind_constant(arena, node, &
                                                           constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_selected_char_kind_constant
        module subroutine eval_one_arg_i32_intrinsic(arena, node, context, name, &
                                                     constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_one_arg_i32_intrinsic
        module subroutine eval_two_arg_i32_intrinsic(arena, node, context, name, &
                                                     constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_two_arg_i32_intrinsic
        module subroutine eval_ibits_constant(arena, node, context, constant_value, &
                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_ibits_constant
        module subroutine eval_merge_constant(arena, node, context, constant_value, &
                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_merge_constant
        module subroutine eval_digits_constant(arena, node, context, constant_value, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_digits_constant
        module subroutine eval_radix_constant(arena, node, constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_radix_constant
        module subroutine eval_exponent_range_constant(arena, node, context, &
                                                       want_max, constant_value, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical, intent(in) :: want_max
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_exponent_range_constant
        module subroutine eval_selected_logical_kind_constant(arena, node, context, &
                                                              constant_value, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_selected_logical_kind_constant
        module function find_integer_parameter_array_decl(arena, name) result(decl)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            type(declaration_node), pointer :: decl
        end function find_integer_parameter_array_decl
        recursive module subroutine fold_i32_array_literal(arena, context, &
                                                           node_index, values, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: node_index
            integer(c_int64_t), allocatable, intent(out) :: values(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_i32_array_literal
        recursive module subroutine fold_i32_array_literal_by_name(arena, context, &
                                                                   name, values, &
                                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer(c_int64_t), allocatable, intent(out) :: values(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_i32_array_literal_by_name
        module subroutine fold_param_array_element_from_arena(arena, node, context, &
                                                              constant_value, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_param_array_element_from_arena
        module subroutine eval_product_constant(arena, node, context, &
                                                constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_product_constant
        module subroutine eval_array_reduction_constant(arena, node, context, name, &
                                                        constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_array_reduction_constant
        module subroutine eval_dot_product_constant(arena, node, context, &
                                                    constant_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_dot_product_constant
        module function character_length_literal_reason(expr) result(reason)
            character(len=*), intent(in) :: expr
            character(len=:), allocatable :: reason
        end function character_length_literal_reason
        module function strip_outer_parentheses(expr) result(text)
            character(len=*), intent(in) :: expr
            character(len=:), allocatable :: text
        end function strip_outer_parentheses
        recursive module function scalar_real_expr_kind(arena, node_index, context) &
            result(vk)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer :: vk
        end function scalar_real_expr_kind
        recursive module function scalar_real_call_kind(arena, node, context) &
            result(vk)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer :: vk
        end function scalar_real_call_kind
        recursive module function scalar_real_intrinsic_kind(arena, node, context) &
            result(vk)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer :: vk
        end function scalar_real_intrinsic_kind
        module function real_intrinsic_is_f64(arena, node, context) result(is_f64)
            logical :: is_f64
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function real_intrinsic_is_f64
        module function real_conversion_intrinsic(name) result(is_conversion)
            logical :: is_conversion
            character(len=*), intent(in) :: name
        end function real_conversion_intrinsic
        module function real_conversion_kind_is_f64(arena, kind_index) result(is_f64)
            logical :: is_f64
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: kind_index
        end function real_conversion_kind_is_f64
        module function is_real_array_reduction(arena, node, context, vk) result(ok)
            logical :: ok
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: vk
        end function is_real_array_reduction
        module function is_real_inquiry_intrinsic(name) result(ok)
            logical :: ok
            character(len=*), intent(in) :: name
        end function is_real_inquiry_intrinsic
        module function inquiry_arg_real_kind(arena, node, context) result(kind_num)
            integer :: kind_num
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function inquiry_arg_real_kind
        module function is_real_dot_product(arena, node, context, vk) result(ok)
            logical :: ok
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: vk
        end function is_real_dot_product
        module subroutine real_opcode(source_op, line, column, opcode, error_msg)
            character(len=*), intent(in) :: source_op
            integer, intent(in) :: line, column
            integer, intent(out) :: opcode
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine real_opcode
        module function is_real_literal(arena, node_index)
            logical :: is_real_literal
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_real_literal
        module function is_boz_literal_text(text) result(is_boz)
            logical :: is_boz
            character(len=*), intent(in) :: text
        end function is_boz_literal_text
        module function node_is_boz_literal(arena, node_index) result(is_boz)
            logical :: is_boz
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function node_is_boz_literal
        module function is_boz_designator(c)
            logical :: is_boz_designator
            character(len=1), intent(in) :: c
        end function is_boz_designator
        module function boz_bits_i32(v) result(bits)
            integer(c_int32_t) :: bits
            integer(c_int64_t), intent(in) :: v
        end function boz_bits_i32
        module subroutine lower_boz_real_bits(arena, node_index, context, want_f64, &
                value, handled, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical, intent(in) :: want_f64
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_boz_real_bits
        module function is_character_literal(arena, node_index)
            logical :: is_character_literal
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_character_literal
        module function is_logical_literal(arena, node_index)
            logical :: is_logical_literal
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_logical_literal
        module function starts_with_quote(text)
            logical :: starts_with_quote
            character(len=*), intent(in) :: text
        end function starts_with_quote
        module subroutine strip_literal_quotes(text, value)
            character(len=*), intent(in) :: text
            character(len=:), allocatable, intent(out) :: value
        end subroutine strip_literal_quotes
        module function logical_i32_value(text) result(value)
            integer(c_int64_t) :: value
            character(len=*), intent(in) :: text
        end function logical_i32_value
        recursive module function literal_is_f64(text, context, reference_index)
            logical :: literal_is_f64
            character(len=*), intent(in) :: text
            type(lowering_context_t), intent(in) :: context
            integer, intent(in), optional :: reference_index
        end function literal_is_f64
        module function named_kind_suffix_is_f64(suffix, context, reference_index) &
                result(is_f64)
            logical :: is_f64
            character(len=*), intent(in) :: suffix
            type(lowering_context_t), intent(in) :: context
            integer, intent(in), optional :: reference_index
        end function named_kind_suffix_is_f64
        module subroutine parse_f64_literal(text, context, value, error_msg, &
                reference_index)
            character(len=*), intent(in) :: text
            type(lowering_context_t), intent(in) :: context
            real(c_double), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: reference_index
        end subroutine parse_f64_literal
        module subroutine emit_module_fmod_artifacts(arena, context, output_path, &
                error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: output_path
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_module_fmod_artifacts
        module subroutine param_at_attributes(arena, param_indices, body_indices, &
                pos, intent_token, is_optional, is_value)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            integer, intent(in) :: pos
            character(len=:), allocatable, intent(out) :: intent_token
            logical, intent(out) :: is_optional
            logical, intent(out) :: is_value
        end subroutine param_at_attributes
        module function procedure_fortran_name(arena, node_index) result(name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable :: name
        end function procedure_fortran_name
        module subroutine fmod_procedure_signature(arena, context, node_index, &
                mod_node, kind_text, nargs, arg_tokens, rank_tokens, extent_tokens, &
                allow_runtime_array)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: node_index
            type(module_node), intent(in), optional :: mod_node
            character(len=:), allocatable, intent(out) :: kind_text
            integer, intent(out) :: nargs
            character(len=:), allocatable, intent(out) :: arg_tokens
            character(len=:), allocatable, intent(out) :: rank_tokens
            character(len=:), allocatable, intent(out) :: extent_tokens
            logical, intent(in), optional :: allow_runtime_array
        end subroutine fmod_procedure_signature
        module subroutine param_at_array_shape(arena, context, param_indices, &
                body_indices, pos, value_kind, rank, extent, allow_runtime_extent)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            integer, intent(in) :: pos
            integer, intent(out) :: value_kind
            integer, intent(out) :: rank
            integer, intent(out) :: extent
            logical, intent(in), optional :: allow_runtime_extent
        end subroutine param_at_array_shape
        module function fmod_component_value_kind(token) result(value_kind)
            integer :: value_kind
            character(len=*), intent(in) :: token
        end function fmod_component_value_kind
    end interface
    interface
        module subroutine check_generic_ambiguity(arena, context, generic_idx, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: generic_idx
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_generic_ambiguity
        module function specifics_indistinguishable(arena, name_a, name_b) result(same)
            logical :: same
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name_a, name_b
        end function specifics_indistinguishable
        module subroutine dummy_signature(arena, proc_name, pos, known, base_name, kind_value, rank, is_proc, is_any)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: proc_name
            integer, intent(in) :: pos
            logical, intent(out) :: known
            character(len=:), allocatable, intent(out) :: base_name
            integer, intent(out) :: kind_value
            integer, intent(out) :: rank
            logical, intent(out) :: is_proc
            logical, intent(out) :: is_any
        end subroutine dummy_signature
        module subroutine refine_dummy_signature(arena, proc_name, pos, kind_value, rank)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: proc_name
            integer, intent(in) :: pos
            integer, intent(inout) :: kind_value
            integer, intent(inout) :: rank
        end subroutine refine_dummy_signature
        module subroutine dummy_signature_at(arena, param_indices, body_indices, pos, known, base_name, kind_value, rank, is_proc, is_any)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            integer, intent(in) :: pos
            logical, intent(out) :: known
            character(len=:), allocatable, intent(out) :: base_name
            integer, intent(out) :: kind_value
            integer, intent(out) :: rank
            logical, intent(out) :: is_proc
            logical, intent(out) :: is_any
        end subroutine dummy_signature_at
        module function dummy_declared_rank(arena, body_indices, param_name) result(rank)
            integer :: rank
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_declared_rank
        module subroutine dummy_decl_signature(arena, body_indices, param_name, found, base_name, kind_value, rank, is_proc, is_any, unresolved)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
            logical, intent(out) :: found
            character(len=:), allocatable, intent(out) :: base_name
            integer, intent(out) :: kind_value
            integer, intent(out) :: rank
            logical, intent(out) :: is_proc
            logical, intent(out) :: is_any
            logical, intent(out) :: unresolved
        end subroutine dummy_decl_signature
        module function arena_proc_param_count(arena, proc_name) result(count)
            integer :: count
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: proc_name
        end function arena_proc_param_count
        module subroutine identifier_name_at(arena, idx, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            character(len=:), allocatable, intent(out) :: name
        end subroutine identifier_name_at
        module subroutine check_array_constructor_compatibility(arena, error_msg, lazy_mode)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in), optional :: lazy_mode
        end subroutine check_array_constructor_compatibility
        module subroutine check_array_constructor_type_specs(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_array_constructor_type_specs
        module subroutine check_one_array_constructor(arena, node_index, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_one_array_constructor
        recursive module subroutine check_array_ctor_elements(arena, elems, spec_class, spec_text, line, col, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: elems(:)
            integer, intent(in) :: spec_class, line, col
            character(len=*), intent(in) :: spec_text
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_array_ctor_elements
        module function array_ctor_typespec_class(type_spec) result(cls)
            integer :: cls
            character(len=*), intent(in) :: type_spec
        end function array_ctor_typespec_class
        module function array_ctor_literal_class(arena, node_index) result(cls)
            integer :: cls
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function array_ctor_literal_class
        module function cmp_class_name(cls) result(name)
            integer, intent(in) :: cls
            character(len=:), allocatable :: name
        end function cmp_class_name
        module subroutine check_gcc_calling_convention_assignments(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_gcc_calling_convention_assignments
        module subroutine parse_gcc_calling_convention_comment(text, name, convention)
            character(len=*), intent(in) :: text
            character(len=:), allocatable, intent(out) :: name, convention
        end subroutine parse_gcc_calling_convention_comment
        module subroutine add_gcc_calling_convention(names, conventions, attr_count, name, convention)
            character(len=64), intent(inout) :: names(:)
            character(len=16), intent(inout) :: conventions(:)
            integer, intent(inout) :: attr_count
            character(len=*), intent(in) :: name, convention
        end subroutine add_gcc_calling_convention
        module function gcc_calling_convention_for_name(names, conventions, attr_count, name) result(convention)
            character(len=64), intent(in) :: names(:)
            character(len=16), intent(in) :: conventions(:)
            integer, intent(in) :: attr_count
            character(len=*), intent(in) :: name
            character(len=:), allocatable :: convention
        end function gcc_calling_convention_for_name
        module function leading_identifier(text) result(name)
            character(len=*), intent(in) :: text
            character(len=:), allocatable :: name
        end function leading_identifier
        module function is_fortran_identifier_char(ch) result(ok)
            logical :: ok
            character(len=1), intent(in) :: ch
        end function is_fortran_identifier_char
        module subroutine check_boz_in_array_constructors(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_boz_in_array_constructors
        recursive module subroutine check_boz_ctor_elements(arena, elems, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: elems(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_boz_ctor_elements
        module subroutine check_boz_literal_contexts(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_boz_literal_contexts
        module function boz_argument_intrinsic(name) result(ok)
            logical :: ok
            character(len=*), intent(in) :: name
        end function boz_argument_intrinsic
        module function boz_assignment_target_typed(arena, target_index) result(ok)
            logical :: ok
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: target_index
        end function boz_assignment_target_typed
        module function boz_compatible_type(type_name) result(ok)
            logical :: ok
            character(len=*), intent(in) :: type_name
        end function boz_compatible_type
        module subroutine declared_type_name_of(arena, name, type_name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: type_name
        end subroutine declared_type_name_of
        module subroutine check_assumed_size_dimension_order(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_assumed_size_dimension_order
        module subroutine check_dims_assumed_size_order(arena, dimension_indices, line, column, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: dimension_indices(:)
            integer, intent(in) :: line, column
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_dims_assumed_size_order
        module subroutine check_intrinsic_external_conflict(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_intrinsic_external_conflict
        module subroutine check_intrinsic_external_scope(arena, scope_indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: scope_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_intrinsic_external_scope
        module subroutine find_bare_external_name(arena, scope_indices, target_name, found_name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: scope_indices(:)
            character(len=*), intent(in) :: target_name
            character(len=:), allocatable, intent(out) :: found_name
        end subroutine find_bare_external_name
        module subroutine check_function_result_save(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_function_result_save
        module subroutine check_result_save_in_body(arena, result_name, body_indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: result_name
            integer, intent(in) :: body_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_result_save_in_body
        module subroutine check_duplicate_contained_procedures(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_duplicate_contained_procedures
        module subroutine check_procedure_names_unique(arena, indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_procedure_names_unique
        module subroutine procedure_def_name(arena, node_index, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
        end subroutine procedure_def_name
        module subroutine check_bit_intrinsic_arg_ranges(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_bit_intrinsic_arg_ranges
        module subroutine check_bit_intrinsic_call(arena, name, arg_indices, line, col, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(in) :: arg_indices(:)
            integer, intent(in) :: line, col
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_bit_intrinsic_call
        recursive module subroutine try_const_int64(arena, node_index, value, ok)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer(c_int64_t), intent(out) :: value
            logical, intent(out) :: ok
        end subroutine try_const_int64
        module function is_integer_text(text) result(is_int)
            logical :: is_int
            character(len=*), intent(in) :: text
        end function is_integer_text
        module subroutine check_scope_nonconstant_bounds(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_scope_nonconstant_bounds
        module subroutine check_decls_nonconstant_bounds(arena, indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_decls_nonconstant_bounds
        recursive module function expr_has_illegal_call(arena, idx) result(found)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            logical :: found
        end function expr_has_illegal_call
        module function arena_has_function_def_named(arena, name) result(found)
            logical :: found
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function arena_has_function_def_named
        module subroutine check_derived_type_names_not_intrinsic(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_derived_type_names_not_intrinsic
        module subroutine check_intrinsic_type_stmt_source(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_intrinsic_type_stmt_source
        module subroutine intrinsic_type_stmt_name(line, name, column)
            character(len=*), intent(in) :: line
            character(len=:), allocatable, intent(out) :: name
            integer, intent(out) :: column
        end subroutine intrinsic_type_stmt_name
        module function derived_type_name_is_intrinsic(name) result(is_intrinsic)
            logical :: is_intrinsic
            character(len=*), intent(in) :: name
        end function derived_type_name_is_intrinsic
        module subroutine check_scope_class_declarations(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_scope_class_declarations
        module subroutine check_decls_class(arena, indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_decls_class
        module subroutine check_automatic_storage_association(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_automatic_storage_association
        module subroutine check_proc_automatic_assoc(arena, param_indices, body_indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: param_indices(:)
            integer, intent(in) :: body_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_proc_automatic_assoc
        module function decl_bound_refs_param(arena, decl, param_indices) result(refs)
            logical :: refs
            type(ast_arena_t), intent(in) :: arena
            type(declaration_node), intent(in) :: decl
            integer, intent(in) :: param_indices(:)
        end function decl_bound_refs_param
        recursive module function expr_refs_name(arena, idx, name) result(found)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            character(len=*), intent(in) :: name
            logical :: found
        end function expr_refs_name
        module function name_in_common(arena, body_indices, name) result(found)
            logical :: found
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: name
        end function name_in_common
        module function name_in_equivalence(arena, body_indices, name) result(found)
            logical :: found
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: name
        end function name_in_equivalence
        module subroutine check_data_source_forms(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_data_source_forms
        module function count_data_statement_nodes(arena) result(total)
            integer :: total
            type(ast_arena_t), intent(in) :: arena
        end function count_data_statement_nodes
        module function strip_data_source_comment(line) result(code)
            character(len=*), intent(in) :: line
            character(len=:), allocatable :: code
        end function strip_data_source_comment
        module function is_data_statement_line(line) result(is_data)
            logical :: is_data
            character(len=*), intent(in) :: line
        end function is_data_statement_line
        module function is_old_style_init_line(line) result(is_old)
            logical :: is_old
            character(len=*), intent(in) :: line
        end function is_old_style_init_line
        module function starts_with_type_keyword(low) result(is_type)
            logical :: is_type
            character(len=*), intent(in) :: low
        end function starts_with_type_keyword
        module subroutine check_format_specifications(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_format_specifications
        module subroutine check_format_tag(arena, query, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(io_statement_query_t), intent(in) :: query
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_format_tag
        module subroutine check_asynchronous_specifier(query, error_msg)
            type(io_statement_query_t), intent(in) :: query
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_asynchronous_specifier
        module function is_character_intrinsic_name(name) result(is_intrinsic)
            logical :: is_intrinsic
            character(len=*), intent(in) :: name
        end function is_character_intrinsic_name
        module subroutine declared_type_of_name(arena, name, type_name, found)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: type_name
            logical, intent(out) :: found
        end subroutine declared_type_of_name
        module subroutine check_format_text(text, line, column, error_msg)
            character(len=*), intent(in) :: text
            integer, intent(in) :: line
            integer, intent(in) :: column
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_format_text
        module subroutine check_zero_repeat(text, run_start, run_end, location, error_msg)
            character(len=*), intent(in) :: text
            integer, intent(in) :: run_start
            integer, intent(in) :: run_end
            character(len=*), intent(in) :: location
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_zero_repeat
        module subroutine check_concatenated_format_source(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_concatenated_format_source
        module function ends_with_continuation(text)
            logical :: ends_with_continuation
            character(len=*), intent(in) :: text
        end function ends_with_continuation
        module subroutine append_continuation_line(logical_line, line)
            character(len=:), allocatable, intent(inout) :: logical_line
            character(len=*), intent(in) :: line
        end subroutine append_continuation_line
        module subroutine check_transfer_line_format(line, line_no, error_msg)
            character(len=*), intent(in) :: line
            integer, intent(in) :: line_no
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_transfer_line_format
        module subroutine check_asynchronous_source(text, line_no, error_msg)
            character(len=*), intent(in) :: text
            integer, intent(in) :: line_no
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_asynchronous_source
        module subroutine strip_line_comment(line, stripped)
            character(len=*), intent(in) :: line
            character(len=:), allocatable, intent(out) :: stripped
        end subroutine strip_line_comment
        module subroutine format_expression_text(text, format_text, split_pos)
            character(len=*), intent(in) :: text
            character(len=:), allocatable, intent(out) :: format_text
            integer, intent(out) :: split_pos
        end subroutine format_expression_text
        module subroutine concatenated_literal_text(text, joined, literal_only)
            character(len=*), intent(in) :: text
            character(len=:), allocatable, intent(out) :: joined
            logical, intent(out) :: literal_only
        end subroutine concatenated_literal_text
        module subroutine check_private_component_access(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_private_component_access
        module function private_component_message(arena, node_index, comp_name, type_name) result(message)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: comp_name, type_name
            character(len=:), allocatable :: message
        end function private_component_message
        module function component_is_private(arena, type_name, comp_name, module_idx)
            logical :: component_is_private
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: type_name, comp_name
            integer, intent(out) :: module_idx
        end function component_is_private
        module subroutine first_private_component(arena, type_name, comp_name, module_idx)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: type_name
            character(len=:), allocatable, intent(out) :: comp_name
            integer, intent(out) :: module_idx
        end subroutine first_private_component
        module function derived_type_node_index(arena, type_name) result(type_idx)
            integer :: type_idx
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: type_name
        end function derived_type_node_index
        module function derived_component_decl(arena, type_name, comp_name, type_idx) result(decl)
            integer :: decl
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: type_name, comp_name
            integer, intent(out) :: type_idx
        end function derived_component_decl
        module function enclosing_module_index(arena, node_index) result(module_idx)
            integer :: module_idx
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function enclosing_module_index
        module function node_within(arena, node_index, ancestor) result(within)
            logical :: within
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index, ancestor
        end function node_within
        recursive module subroutine designator_type_name(arena, idx, type_name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            character(len=:), allocatable, intent(out) :: type_name
        end subroutine designator_type_name
        module subroutine declared_derived_type_name(arena, decl, type_name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: decl
            character(len=:), allocatable, intent(out) :: type_name
        end subroutine declared_derived_type_name
        module subroutine check_data_allocatable_components(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_data_allocatable_components
        module subroutine check_alloc_pointer_targets(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_alloc_pointer_targets
        module subroutine check_constant_expression_overflow(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_constant_expression_overflow
        module subroutine check_pointer_target_contracts(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_pointer_target_contracts
        module subroutine check_present_argument_subobject(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_present_argument_subobject
        module subroutine check_abstract_interface_pointer(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_abstract_interface_pointer
        module function pointer_declaration_line(arena, name) result(line_no)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer :: line_no
        end function pointer_declaration_line
        module subroutine check_proc_pointer_targets(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_proc_pointer_targets
        module function name_is_proc_pointer(arena, name) result(is_proc_ptr)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            logical :: is_proc_ptr
        end function name_is_proc_pointer
        module function name_is_data_object(arena, name) result(is_data)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            logical :: is_data
        end function name_is_data_object
        module function name_is_visible_procedure(arena, name) result(is_visible)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            logical :: is_visible
        end function name_is_visible_procedure
        module subroutine enclosing_procedure_of(arena, node_index, name, is_recursive)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
            logical, intent(out) :: is_recursive
        end subroutine enclosing_procedure_of
        module subroutine check_pointer_intent_actuals(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_pointer_intent_actuals
        module subroutine dummy_pointer_intent(arena, proc_name, position, &
                                               is_pointer, intent_text)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: proc_name
            integer, intent(in) :: position
            logical, intent(out) :: is_pointer
            character(len=:), allocatable, intent(out) :: intent_text
        end subroutine dummy_pointer_intent
        module subroutine param_node_name(arena, node_index, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
        end subroutine param_node_name
        module subroutine body_declaration_attributes(arena, body_indices, name, &
                                                       found, is_pointer, intent_text)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: name
            logical, intent(out) :: found, is_pointer
            character(len=:), allocatable, intent(out) :: intent_text
        end subroutine body_declaration_attributes
        module subroutine declared_pointer_intent(arena, name, found, is_pointer, &
                                                  intent_text)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            logical, intent(out) :: found, is_pointer
            character(len=:), allocatable, intent(out) :: intent_text
        end subroutine declared_pointer_intent
        module subroutine check_pointer_source_forms(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_pointer_source_forms
        module function pointer_statement_line(arena, name) result(line_no)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer :: line_no
        end function pointer_statement_line
        module subroutine check_present_source_line(code, line_no, error_msg)
            character(len=*), intent(in) :: code
            integer, intent(in) :: line_no
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_present_source_line
        module function is_plain_identifier(text) result(plain)
            character(len=*), intent(in) :: text
            logical :: plain
        end function is_plain_identifier
        module subroutine get_pointer_source_lines(arena, source)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: source
        end subroutine get_pointer_source_lines
        module subroutine check_cray_pointer_line(code, line_no, error_msg)
            character(len=*), intent(in) :: code
            integer, intent(in) :: line_no
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_cray_pointer_line
        module subroutine check_associated_target_line(code, line_no, error_msg)
            character(len=*), intent(in) :: code
            integer, intent(in) :: line_no
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_associated_target_line
        module subroutine check_parenthesised_actual_line(arena, code, line_no, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: code
            integer, intent(in) :: line_no
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_parenthesised_actual_line
        module subroutine find_call_paren(low, name, from, open_pos)
            character(len=*), intent(in) :: low
            character(len=*), intent(in) :: name
            integer, intent(in) :: from
            integer, intent(out) :: open_pos
        end subroutine find_call_paren
        module subroutine matching_paren(text, open_pos, close_pos)
            character(len=*), intent(in) :: text
            integer, intent(in) :: open_pos
            integer, intent(out) :: close_pos
        end subroutine matching_paren
        module subroutine top_level_args(text, starts, ends, n_args)
            character(len=*), intent(in) :: text
            integer, intent(out) :: starts(:), ends(:), n_args
        end subroutine top_level_args
        module function is_parenthesised(text) result(wrapped)
            character(len=*), intent(in) :: text
            logical :: wrapped
        end function is_parenthesised
        module subroutine check_declaration_conflicts(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_declaration_conflicts
        module subroutine check_scope_decl_conflicts(arena, indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_scope_decl_conflicts
        module subroutine check_procedure_type_conflicts(arena, indices, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_procedure_type_conflicts
        module function procedure_decl_has_interface(decl) result(has_iface)
            logical :: has_iface
            type(declaration_node), intent(in) :: decl
        end function procedure_decl_has_interface
        module subroutine typed_declaration_position(arena, indices, name, &
                                                     line, column)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=*), intent(in) :: name
            integer, intent(out) :: line, column
        end subroutine typed_declaration_position
        module function proc_decl_name_count(decl) result(count)
            integer :: count
            type(declaration_node), intent(in) :: decl
        end function proc_decl_name_count
        module function proc_decl_name_at(decl, k) result(name)
            character(len=:), allocatable :: name
            type(declaration_node), intent(in) :: decl
            integer, intent(in) :: k
        end function proc_decl_name_at
        module subroutine check_null_mold_assignments(arena, indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_null_mold_assignments
        module subroutine null_mold_name(arena, idx, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            character(len=:), allocatable, intent(out) :: name
        end subroutine null_mold_name
        module subroutine declared_type_and_rank(arena, indices, name, &
                                                 type_name, is_array, found)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: type_name
            logical, intent(out) :: is_array
            logical, intent(out) :: found
        end subroutine declared_type_and_rank
        module function base_type_name(text) result(base)
            character(len=:), allocatable :: base
            character(len=*), intent(in) :: text
        end function base_type_name
        module subroutine check_polymorphic_entity_attributes(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_polymorphic_entity_attributes
        module subroutine check_deferred_length_attributes(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_deferred_length_attributes
        module subroutine check_pointer_shape_specs(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_pointer_shape_specs
        module subroutine check_alloc_definition_contexts(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_alloc_definition_contexts
        module subroutine check_scope_alloc_targets(arena, body_indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_scope_alloc_targets
        module subroutine check_definable_target(arena, body_indices, target_index, &
                                                 context_name, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            integer, intent(in) :: target_index
            character(len=*), intent(in) :: context_name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_definable_target
        module subroutine check_argument_definition_contexts(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_argument_definition_contexts
        module function prefix_has_pure(prefix_keywords) result(is_pure)
            logical :: is_pure
            character(len=16), allocatable, intent(in) :: prefix_keywords(:)
        end function prefix_has_pure
        module subroutine check_scope_call_arguments(arena, body_indices, in_pure, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            logical, intent(in) :: in_pure
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_scope_call_arguments
        module subroutine check_call_actual_attributes(arena, body_indices, &
                                                       callee_name, arg_indices, &
                                                       in_pure, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: arg_indices(:)
            logical, intent(in) :: in_pure
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_call_actual_attributes
        module subroutine check_one_actual(arena, body_indices, actual_index, &
                                           dummy_name, dummy_alloc, dummy_ptr, &
                                           dummy_definable, dummy_ptr_intent_in, &
                                           in_pure, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            integer, intent(in) :: actual_index
            character(len=*), intent(in) :: dummy_name
            logical, intent(in) :: dummy_alloc, dummy_ptr, dummy_definable
            logical, intent(in) :: dummy_ptr_intent_in
            logical, intent(in) :: in_pure
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_one_actual
        module function decl_display_name(decl) result(name)
            type(declaration_node), intent(in) :: decl
            character(len=:), allocatable :: name
        end function decl_display_name
        module function decl_names_include_dummy(arena, decl) result(is_dummy)
            logical :: is_dummy
            type(ast_arena_t), intent(in) :: arena
            type(declaration_node), intent(in) :: decl
        end function decl_names_include_dummy
        module function decl_names_have_pointer_attr(arena, decl) result(has_attr)
            logical :: has_attr
            type(ast_arena_t), intent(in) :: arena
            type(declaration_node), intent(in) :: decl
        end function decl_names_have_pointer_attr
        module function name_has_pointer_attr_stmt(arena, name) result(has_attr)
            logical :: has_attr
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function name_has_pointer_attr_stmt
        module function decl_declares_name(decl, name) result(declares)
            logical :: declares
            type(declaration_node), intent(in) :: decl
            character(len=*), intent(in) :: name
        end function decl_declares_name
        module function name_is_dummy_anywhere(arena, name) result(is_dummy)
            logical :: is_dummy
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function name_is_dummy_anywhere
        module function params_contain_name(arena, param_indices, name) &
                result(found)
            logical :: found
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: param_indices(:)
            character(len=*), intent(in) :: name
        end function params_contain_name
        module subroutine param_name_at(arena, param_index, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: param_index
            character(len=:), allocatable, intent(out) :: name
        end subroutine param_name_at
        module subroutine procedure_signature(arena, name, param_indices, &
                                               body_indices, found)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, allocatable, intent(out) :: param_indices(:)
            integer, allocatable, intent(out) :: body_indices(:)
            logical, intent(out) :: found
        end subroutine procedure_signature
        module subroutine scope_decl_for_name(arena, indices, name, decl_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=*), intent(in) :: name
            integer, intent(out) :: decl_index
        end subroutine scope_decl_for_name
        module subroutine module_decl_for_name(arena, name, decl_index)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(out) :: decl_index
        end subroutine module_decl_for_name
        module subroutine target_base_name(arena, node_index, root_name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: root_name
        end subroutine target_base_name
        recursive module subroutine check_data_object_components(arena, idx, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_data_object_components
    end interface
    interface
        module subroutine check_generic_interface_forms(arena, error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_generic_interface_forms
        module subroutine generic_source_lines(source, lines, count)
        character(len=*), intent(in) :: source
        character(len=512), allocatable, intent(out) :: lines(:)
        integer, intent(out) :: count
        end subroutine generic_source_lines
        module function stmt_starts(line, kw) result(yes)
        character(len=*), intent(in) :: line
        character(len=*), intent(in) :: kw
        logical :: yes
        end function stmt_starts
        module function identifier_after(text, from) result(name)
        character(len=:), allocatable :: name
        character(len=*), intent(in) :: text
        integer, intent(in) :: from
        end function identifier_after
        module subroutine append_owned_name(tab, owners, n, name, owner)
        character(len=64), intent(inout) :: tab(:)
        integer, intent(inout) :: owners(:)
        integer, intent(inout) :: n
        character(len=*), intent(in) :: name
        integer, intent(in) :: owner
        end subroutine append_owned_name
        module function owned_name_present(tab, owners, n, name, owner) result(yes)
        character(len=64), intent(in) :: tab(:)
        integer, intent(in) :: owners(:)
        integer, intent(in) :: n
        character(len=*), intent(in) :: name
        integer, intent(in) :: owner
        logical :: yes
        end function owned_name_present
        module subroutine interface_regions(lines, count, depth, iface_name)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        integer, allocatable, intent(out) :: depth(:)
        character(len=64), allocatable, intent(out) :: iface_name(:)
        end subroutine interface_regions
        module function is_plain_generic_name(name) result(yes)
        character(len=*), intent(in) :: name
        logical :: yes
        end function is_plain_generic_name
        module subroutine check_generic_binding_syntax(lines, count, error_msg)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_generic_binding_syntax
        module subroutine interface_body_header(text, name, signature, ok)
        character(len=*), intent(in) :: text
        character(len=:), allocatable, intent(out) :: name
        character(len=:), allocatable, intent(out) :: signature
        logical, intent(out) :: ok
        end subroutine interface_body_header
        module subroutine check_implicit_interface_ambiguity(lines, count, error_msg)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_implicit_interface_ambiguity
        module subroutine append_name_list(tab, owners, n, rest, owner)
        character(len=64), intent(inout) :: tab(:)
        integer, intent(inout) :: owners(:)
        integer, intent(inout) :: n
        character(len=*), intent(in) :: rest
        integer, intent(in) :: owner
        end subroutine append_name_list
        module subroutine program_unit_ids(lines, count, ids)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        integer, allocatable, intent(out) :: ids(:)
        end subroutine program_unit_ids
        module subroutine collect_procedure_tables(lines, count, defs, def_owner, ndef, &
        bodies, body_owner, nbody, gens, &
        gen_owner, ngen, exts, ext_owner, next)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=64), intent(inout) :: defs(:), bodies(:), gens(:), exts(:)
        integer, intent(inout) :: def_owner(:), body_owner(:), gen_owner(:), &
        ext_owner(:)
        integer, intent(out) :: ndef, nbody, ngen, next
        end subroutine collect_procedure_tables
        module subroutine check_module_procedure_targets(lines, count, error_msg)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_module_procedure_targets
        module subroutine generic_block_specifics(lines, count, header_line, specs, nspec)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        integer, intent(in) :: header_line
        character(len=64), intent(inout) :: specs(:)
        integer, intent(out) :: nspec
        integer :: owners(size(specs))
        end subroutine generic_block_specifics
        module subroutine check_generic_name_collisions(lines, count, error_msg)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_generic_name_collisions
        module subroutine module_export_table(lines, count, mods, nmod, names, owner, nname)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=64), intent(inout) :: mods(:)
        integer, intent(out) :: nmod
        character(len=64), intent(inout) :: names(:)
        integer, intent(inout) :: owner(:)
        integer, intent(out) :: nname
        end subroutine module_export_table
        module function used_module_index(text, mods, nmod) result(idx)
        character(len=*), intent(in) :: text
        character(len=64), intent(in) :: mods(:)
        integer, intent(in) :: nmod
        integer :: idx
        end function used_module_index
        module subroutine check_use_shadows_program_unit(lines, count, error_msg)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_use_shadows_program_unit
        module function use_makes_name_accessible(text, name) result(yes)
        character(len=*), intent(in) :: text
        character(len=*), intent(in) :: name
        logical :: yes
        end function use_makes_name_accessible
        module function line_references_name(line, name) result(yes)
        character(len=*), intent(in) :: line
        character(len=*), intent(in) :: name
        logical :: yes
        end function line_references_name
        module function preceded_by_component_selector(line, pos) result(yes)
        character(len=*), intent(in) :: line
        integer, intent(in) :: pos
        logical :: yes
        end function preceded_by_component_selector
        module subroutine check_ambiguous_use_association(lines, count, error_msg)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_ambiguous_use_association
        module function generic_extends_own_name(lines, count, mods, midx, name) result(yes)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=64), intent(in) :: mods(:)
        integer, intent(in) :: midx
        character(len=*), intent(in) :: name
        logical :: yes
        end function generic_extends_own_name
        module subroutine ambiguous_reference_line(lines, first, last, name, found_line)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: first, last
        character(len=*), intent(in) :: name
        integer, intent(out) :: found_line
        end subroutine ambiguous_reference_line
        module subroutine scoping_regions(lines, count, depth, region)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        integer, intent(in) :: depth(:)
        integer, allocatable, intent(out) :: region(:)
        end subroutine scoping_regions
        module subroutine check_typebound_generic_inheritance(arena, lines, count, error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_typebound_generic_inheritance
        module function bindings_indistinguishable(arena, name_a, name_b, tname, tparent, nt) result(same)
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: name_a, name_b
        character(len=64), intent(in) :: tname(:), tparent(:)
        integer, intent(in) :: nt
        logical :: same
        end function bindings_indistinguishable
        module function base_types_related(base_a, base_b, tname, tparent, nt) result(related)
        character(len=*), intent(in) :: base_a, base_b
        character(len=64), intent(in) :: tname(:), tparent(:)
        integer, intent(in) :: nt
        logical :: related
        end function base_types_related
        module function declared_type_index(base, tname, nt) result(idx)
        character(len=*), intent(in) :: base
        character(len=64), intent(in) :: tname(:)
        integer, intent(in) :: nt
        integer :: idx
        end function declared_type_index
        module subroutine collect_type_generics(lines, count, tname, tparent, nt, gspec, &
        gtarget, gtype, gline, ng)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=64), intent(inout) :: tname(:), tparent(:)
        integer, intent(out) :: nt
        character(len=64), intent(inout) :: gspec(:), gtarget(:)
        integer, intent(inout) :: gtype(:), gline(:)
        integer, intent(out) :: ng
        end subroutine collect_type_generics
        module function squeeze_blanks(text) result(packed)
        character(len=:), allocatable :: packed
        character(len=*), intent(in) :: text
        end function squeeze_blanks
        recursive module function type_extends_type(tname, tparent, nt, child, ancestor) result(yes)
        character(len=64), intent(in) :: tname(:), tparent(:)
        integer, intent(in) :: nt, child, ancestor
        logical :: yes
        end function type_extends_type
        module subroutine check_intrinsic_assignment_redefinition(arena, lines, count, &
        error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_intrinsic_assignment_redefinition
        module function intrinsic_assignment_defined(base_l, base_r) result(yes)
        character(len=*), intent(in) :: base_l, base_r
        logical :: yes
        end function intrinsic_assignment_defined
        module function is_numeric_base_type(base) result(yes)
        character(len=*), intent(in) :: base
        logical :: yes
        end function is_numeric_base_type
        module subroutine check_generic_call_resolves(arena, lines, count, error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_generic_call_resolves
        module subroutine generic_union_specifics(lines, count, name, specs, nspec)
        character(len=512), intent(in) :: lines(:)
        integer, intent(in) :: count
        character(len=*), intent(in) :: name
        character(len=64), intent(inout) :: specs(:)
        integer, intent(out) :: nspec
        end subroutine generic_union_specifics
        module subroutine literal_actual_types(text, actuals, nactual)
        character(len=*), intent(in) :: text
        character(len=64), intent(inout) :: actuals(:)
        integer, intent(out) :: nactual
        end subroutine literal_actual_types
        module function literal_base_type(item) result(base)
        character(len=:), allocatable :: base
        character(len=*), intent(in) :: item
        end function literal_base_type
        module subroutine generic_call_matches(arena, specs, nspec, actuals, nactual, &
        matched, resolvable)
        type(ast_arena_t), intent(in) :: arena
        character(len=64), intent(in) :: specs(:)
        integer, intent(in) :: nspec
        character(len=64), intent(in) :: actuals(:)
        integer, intent(in) :: nactual
        logical, intent(out) :: matched, resolvable
        end subroutine generic_call_matches
    end interface
    interface
        module subroutine check_result_and_entry_rules(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_result_and_entry_rules
    end interface
    interface
        module subroutine check_constant_initialization_exprs(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_constant_initialization_exprs
        module subroutine check_scope_const_inits(arena, indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_scope_const_inits
        module subroutine check_async_specifiers(arena, indices, specifiers, line, &
                                                 col, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            type(io_specifier_t), intent(in) :: specifiers(:)
            integer, intent(in) :: line, col
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_async_specifiers
        module subroutine bare_name_const_reason(arena, indices, text, reason)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=*), intent(in) :: text
            character(len=:), allocatable, intent(out) :: reason
        end subroutine bare_name_const_reason
        recursive module subroutine const_expr_reason(arena, indices, idx, &
                                                      loop_names, reason)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            integer, intent(in) :: idx
            character(len=*), intent(in) :: loop_names
            character(len=:), allocatable, intent(out) :: reason
        end subroutine const_expr_reason
        recursive module subroutine call_const_reason(arena, indices, nd, &
                                                      loop_names, reason)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            type(call_or_subscript_node), intent(in) :: nd
            character(len=*), intent(in) :: loop_names
            character(len=:), allocatable, intent(out) :: reason
        end subroutine call_const_reason
        module subroutine identifier_const_reason(arena, indices, name, &
                                                  loop_names, reason)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            character(len=*), intent(in) :: name
            character(len=*), intent(in) :: loop_names
            character(len=:), allocatable, intent(out) :: reason
        end subroutine identifier_const_reason
        module subroutine shape_inquiry_reason(arena, indices, arg_index, reason)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            integer, intent(in) :: arg_index
            character(len=:), allocatable, intent(out) :: reason
        end subroutine shape_inquiry_reason
        module function declaration_declares_name(decl, lname) result(declares)
            type(declaration_node), intent(in) :: decl
            character(len=*), intent(in) :: lname
            logical :: declares
        end function declaration_declares_name
    end interface
    interface
        module subroutine collect_inferred_symbols(arena, root_index, context, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_inferred_symbols
        module subroutine collect_explicit_decl_names(arena, root_index, context, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_explicit_decl_names
        module subroutine collect_module_export_names(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_module_export_names
        recursive module subroutine mark_explicit_declarations(arena, node_index, &
                                                               context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
        end subroutine mark_explicit_declarations
        module function name_is_explicitly_declared(context, name) result(found)
            logical :: found
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function name_is_explicitly_declared
        module subroutine add_explicit_decl_name(context, name)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
        end subroutine add_explicit_decl_name
        module subroutine try_seed_inferred_symbol(arena, node_index, name, &
                                                   context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: name
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_seed_inferred_symbol
        module function inferred_type_to_value_kind(inferred, context) result(vk)
            integer :: vk
            type(mono_type_t), intent(in) :: inferred
            type(lowering_context_t), intent(in), optional :: context
        end function inferred_type_to_value_kind
        module subroutine seed_implicit_do_variables(arena, context, unit, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: unit
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine seed_implicit_do_variables
        integer module function find_or_implicit_symbol(context, name, &
                                                        error_msg) result(index)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end function find_or_implicit_symbol
    end interface
    interface
        module function null_ptr_operand(context) result(op)
            type(lowering_context_t), intent(in) :: context
            type(lr_operand_desc_t) :: op
        end function null_ptr_operand
        module subroutine define_c_ptr_symbol(context, name, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_c_ptr_symbol
        module subroutine call_or_subscript_arg_indices(arena, node_index, &
                                                         arg_indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, allocatable, intent(out) :: arg_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine call_or_subscript_arg_indices
        module function is_named_call(arena, node_index, name)
            logical :: is_named_call
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: name
        end function is_named_call
        recursive module subroutine lower_c_ptr_expression(arena, node_index, &
                                                           context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_ptr_expression
        module subroutine lower_c_ptr_result_call(arena, node, ext_idx, context, &
                                                  value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_ptr_result_call
        module subroutine lower_c_loc(arena, arg_indices, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_loc
        module subroutine c_f_pointer_shape_extents(arena, shape_index, extents, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: shape_index
            integer, allocatable, intent(out) :: extents(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine c_f_pointer_shape_extents
        module subroutine associate_c_f_pointer_array(arena, shape_index, context, &
                                                       symbol_index, ptr_value, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: shape_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: ptr_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine associate_c_f_pointer_array
        module subroutine lower_c_associated(arena, arg_indices, context, value, &
                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_associated
        module subroutine lower_c_f_pointer(arena, arg_indices, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_f_pointer
    end interface
    interface
        module subroutine lower_transfer_intrinsic(arena, node, context, target_kind, &
                                                    value, handled, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: target_kind
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_transfer_intrinsic
        module subroutine lower_transfer_source_element(arena, node_index, context, &
                                                         source_kind, linear_index, &
                                                         value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: source_kind
            integer(c_int64_t), intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_transfer_source_element
        module function transfer_array_source_symbol(arena, node_index, context) &
                result(symbol_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer :: symbol_index
        end function transfer_array_source_symbol
        module function transfer_operand_kind(arena, node_index, context) result(kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer :: kind
        end function transfer_operand_kind
        module function transfer_operand_bytes(arena, node_index, value_kind, context) &
                result(bytes)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index, value_kind
            type(lowering_context_t), intent(in) :: context
            integer :: bytes
        end function transfer_operand_bytes
        module function transfer_kind_bytes(value_kind) result(bytes)
            integer, intent(in) :: value_kind
            integer :: bytes
        end function transfer_kind_bytes
        module function transfer_pair_supported(source_kind, target_kind) result(ok)
            integer, intent(in) :: source_kind, target_kind
            logical :: ok
        end function transfer_pair_supported
        module function transfer_alloca(context, kind, address, error_msg) result(ok)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: kind
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
            logical :: ok
        end function transfer_alloca
        module function transfer_store(context, kind, value, address, error_msg) &
                result(ok)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: kind
            type(lr_operand_desc_t), intent(in) :: value
            type(lr_operand_desc_t), intent(in) :: address
            character(len=:), allocatable, intent(out) :: error_msg
            logical :: ok
        end function transfer_store
        module function transfer_load(context, kind, address, value, error_msg) &
                result(ok)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: kind
            type(lr_operand_desc_t), intent(in) :: address
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            logical :: ok
        end function transfer_load
        module subroutine lower_transfer_array_assignment(arena, node, symbol_index, &
                                                           context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_transfer_array_assignment
        recursive module subroutine lower_i32_expression(arena, node_index, &
                                                          context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_expression
        module subroutine lower_i32_pow(arena, exp_index, context, base, value, &
                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: exp_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: base
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_pow
        module subroutine lower_i32_call(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_call
        module subroutine lower_storage_size_intrinsic(arena, node, context, &
                                                        value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_storage_size_intrinsic
        module subroutine lower_c_sizeof_intrinsic(arena, node, context, &
                                                   value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_sizeof_intrinsic
        module subroutine lower_kind_intrinsic(arena, node, context, value, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_kind_intrinsic
        module subroutine lower_i32_array_element(arena, node, context, value, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_array_element
    end interface
    interface
        recursive module subroutine lower_do_loop(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(do_loop_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_do_loop
        recursive module subroutine lower_counted_loop(arena, var_name, start_expr_index, &
                                             end_expr_index, step_expr_index, line, &
                                             column, body, context, value, &
                                             error_msg, construct_name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: var_name
            integer, intent(in) :: start_expr_index, end_expr_index
            integer, intent(in) :: step_expr_index, line, column
            class(counted_loop_body_t), intent(in) :: body
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: construct_name
        end subroutine lower_counted_loop
        module subroutine begin_loop_branch_target(context, target, exit_block, &
                                                   latch_block, construct_name)
            type(lowering_context_t), intent(inout) :: context
            type(loop_branch_target_t), target, intent(out) :: target
            integer(c_int32_t), intent(in) :: exit_block, latch_block
            character(len=*), intent(in), optional :: construct_name
        end subroutine begin_loop_branch_target
        module subroutine end_loop_branch_target(context, target, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(loop_branch_target_t), intent(in) :: target
            character(len=:), allocatable, intent(inout) :: error_msg
        end subroutine end_loop_branch_target
        module subroutine lower_loop_branch(context, is_cycle, label, error_msg)
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: is_cycle
            character(len=:), allocatable, intent(in) :: label
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_loop_branch
        module subroutine begin_loop_cycle_tracking(context, saved)
            type(lowering_context_t), intent(inout) :: context
            type(loop_cycle_state_t), intent(out) :: saved
        end subroutine begin_loop_cycle_tracking
        module subroutine end_loop_cycle_tracking(context, saved)
            type(lowering_context_t), intent(inout) :: context
            type(loop_cycle_state_t), intent(inout) :: saved
        end subroutine end_loop_cycle_tracking
        module subroutine record_loop_cycle(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine record_loop_cycle
        module subroutine merge_loop_cycle_values(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine merge_loop_cycle_values
        module subroutine record_loop_exit(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine record_loop_exit
        module subroutine begin_loop_exit_tracking(context, saved_blocks, &
                                                   saved_values, saved_count)
            type(lowering_context_t), intent(inout) :: context
            integer(c_int32_t), allocatable, intent(out) :: saved_blocks(:)
            type(lr_operand_desc_t), allocatable, intent(out) :: saved_values(:,:)
            integer, intent(out) :: saved_count
        end subroutine begin_loop_exit_tracking
        module subroutine end_loop_exit_tracking(context, saved_blocks, &
                                                 saved_values, saved_count)
            type(lowering_context_t), intent(inout) :: context
            integer(c_int32_t), allocatable, intent(inout) :: saved_blocks(:)
            type(lr_operand_desc_t), allocatable, intent(inout) :: saved_values(:,:)
            integer, intent(in) :: saved_count
        end subroutine end_loop_exit_tracking
        module subroutine merge_loop_exit_values(context, symbol_index, &
                                                 header_value, header_block, &
                                                 error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: header_value
            integer(c_int32_t), intent(in) :: header_block
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine merge_loop_exit_values
        module subroutine collect_carried_symbols(context, indices, count)
            type(lowering_context_t), intent(in) :: context
            integer, allocatable, intent(out) :: indices(:)
            integer, intent(out) :: count
        end subroutine collect_carried_symbols
        module subroutine prepare_carried_entry_value(context, symbol_index, &
                                                      value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine prepare_carried_entry_value
        module function carried_backedge_operand(context, symbol_index, &
                                                 reserved_vreg) result(operand)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
            integer(c_int32_t), intent(in) :: reserved_vreg
            type(lr_operand_desc_t) :: operand
        end function carried_backedge_operand
        module function emit_carried_phi(context, symbol_index, &
                                         entry_value, entry_block, &
                                         backedge_value, back_block, &
                                         header_value, error_msg)
            logical :: emit_carried_phi
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: entry_value
            integer(c_int32_t), intent(in) :: entry_block
            type(lr_operand_desc_t), intent(in) :: backedge_value
            integer(c_int32_t), intent(in) :: back_block
            type(lr_operand_desc_t), intent(out) :: header_value
            character(len=:), allocatable, intent(out) :: error_msg
        end function emit_carried_phi
        module function emit_carried_copy(context, symbol_index, &
                                          backedge_value, result, error_msg)
            logical :: emit_carried_copy
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: backedge_value
            type(lr_operand_desc_t), intent(out) :: result
            character(len=:), allocatable, intent(out) :: error_msg
        end function emit_carried_copy
        module subroutine reserve_backedge_value(context, vreg, error_msg)
            type(lowering_context_t), intent(in) :: context
            integer(c_int32_t), intent(out) :: vreg
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reserve_backedge_value
        recursive module subroutine parse_i32_constant(arena, node_index, value, &
                                                        name, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer(c_int64_t), intent(out) :: value
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine parse_i32_constant
        module function is_carried_kind(value_kind)
            logical :: is_carried_kind
            integer, intent(in) :: value_kind
        end function is_carried_kind
    end interface
    interface
        module subroutine lower_do_while(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(do_while_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_do_while
    end interface
    interface
        module subroutine check_storage_association_restrictions(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_storage_association_restrictions
        module subroutine storage_source_lines(arena, lines, line_count, found)
            type(ast_arena_t), intent(in) :: arena
            character(len=256), allocatable, intent(out) :: lines(:)
            integer, intent(out) :: line_count
            logical, intent(out) :: found
        end subroutine storage_source_lines
        module subroutine append_storage_name(names, count, name)
            character(len=*), intent(inout) :: names(:)
            integer, intent(inout) :: count
            character(len=*), intent(in) :: name
        end subroutine append_storage_name
        module function storage_name_listed(names, count, name) result(listed)
            logical :: listed
            character(len=*), intent(in) :: names(:)
            integer, intent(in) :: count
            character(len=*), intent(in) :: name
        end function storage_name_listed
    end interface
    interface
        module subroutine check_array_shape_expressions(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_array_shape_expressions
    end interface
    interface
        module subroutine check_purity_attribute_restrictions(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_purity_attribute_restrictions
    end interface
    interface
        module subroutine check_comparison_operand_types(arena, bin_op, left_idx, &
                                                          right_idx, line, col, &
                                                          context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: bin_op
            integer, intent(in) :: left_idx, right_idx, line, col
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_comparison_operand_types
        module function is_relational_operator(op) result(is_rel)
            logical :: is_rel
            character(len=*), intent(in) :: op
        end function is_relational_operator
        recursive module function comparison_operand_class(arena, node_index, &
                                                            context) result(cls)
            integer :: cls
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function comparison_operand_class
        module function comparison_value_kind_class(value_kind) result(cls)
            integer :: cls
            integer, intent(in) :: value_kind
        end function comparison_value_kind_class
        module function is_hollerith_literal(arena, node_index) result(is_holl)
            logical :: is_holl
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_hollerith_literal
    end interface
    interface
        module subroutine lower_enum_block(arena, node_index, context, error_msg, &
                                           handled)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(out) :: handled
        end subroutine lower_enum_block
        module function enumerator_value(node, idx) result(value)
            type(enum_node), intent(in) :: node
            integer, intent(in) :: idx
            integer(c_int64_t) :: value
        end function enumerator_value
        module subroutine bind_enum_constant(context, name, value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            integer(c_int64_t), intent(in) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_enum_constant
    end interface
    interface
        module function alloc_desc_dim_offset(dim, field) result(offset)
            integer, intent(in) :: dim
            integer(c_int64_t), intent(in) :: field
            integer(c_int64_t) :: offset
        end function alloc_desc_dim_offset
        module subroutine emit_alloc_desc_header(context, descriptor, value_kind, &
                                                 rank, error_msg, element_bytes)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            integer, intent(in) :: value_kind
            integer, intent(in) :: rank
            character(len=:), allocatable, intent(out) :: error_msg
            integer(c_int64_t), intent(in), optional :: element_bytes
        end subroutine emit_alloc_desc_header
        module subroutine emit_alloc_desc_flags(context, descriptor, &
                                                allocated_state, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            logical, intent(in) :: allocated_state
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_alloc_desc_flags
        module subroutine emit_alloc_desc_set_dim(context, descriptor, dim, &
                                                  lower_i64, extent_i64, &
                                                  stride_i64, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            integer, intent(in) :: dim
            type(lr_operand_desc_t), intent(in) :: lower_i64
            type(lr_operand_desc_t), intent(in) :: extent_i64
            type(lr_operand_desc_t), intent(in) :: stride_i64
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_alloc_desc_set_dim
        module subroutine emit_alloc_desc_load_lower(context, descriptor, dim, &
                                                     lower_i64, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            integer, intent(in) :: dim
            type(lr_operand_desc_t), intent(out) :: lower_i64
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_alloc_desc_load_lower
        module subroutine emit_alloc_desc_load_extent(context, descriptor, dim, &
                                                      extent_i64, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            integer, intent(in) :: dim
            type(lr_operand_desc_t), intent(out) :: extent_i64
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_alloc_desc_load_extent
        module subroutine emit_alloc_desc_load_upper(context, descriptor, dim, &
                                                     upper_i64, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            integer, intent(in) :: dim
            type(lr_operand_desc_t), intent(out) :: upper_i64
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_alloc_desc_load_upper
        module subroutine emit_alloc_desc_allocate_shape(context, descriptor, &
                                                         value_kind, rank, &
                                                         extents_i64, error_msg, &
                                                         lowers_i64, element_bytes)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            integer, intent(in) :: value_kind
            integer, intent(in) :: rank
            type(lr_operand_desc_t), intent(in) :: extents_i64(:)
            character(len=:), allocatable, intent(out) :: error_msg
            type(lr_operand_desc_t), intent(in), optional :: lowers_i64(:)
            integer(c_int64_t), intent(in), optional :: element_bytes
        end subroutine emit_alloc_desc_allocate_shape
        module subroutine emit_alloc_desc_clear(context, descriptor, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: descriptor
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_alloc_desc_clear
    end interface
    ! OPEN/CLOSE and file-unit WRITE lowering lives in a descendant so the
    ! compiler's I/O service has an explicit, independently buildable seam.
    public :: parse_open_spec, spec_lower, lower_open, open_status_operand
    public :: open_file_operands, unit_string_operand, allocate_newunit
    public :: mark_unit_symbol, store_io_status
    public :: store_iostat_value, store_iomsg_text, runtime_iostat_operand
    public :: lower_close, unit_number_operand, unit_spec_text
    public :: load_unit_file_ptr, is_file_unit_write
    public :: lower_write_file
    public :: store_write_iostat_success, file_write_value_kind
    public :: lower_file_write_item, lower_file_write_newline
    public :: lower_file_write_formatted, fortran_fmt_to_c, read_fmt_int

    interface
        module subroutine parse_open_spec(spec, unit_str, newunit_var, file_path, &
                                          file_quoted, status_str, status_quoted, &
                                          form_str, access_str, sign_str, &
                                          iostat_var, iomsg_var, error_msg)
            character(len=*), intent(in) :: spec
            character(len=:), allocatable, intent(out) :: unit_str
            character(len=:), allocatable, intent(out) :: newunit_var
            character(len=:), allocatable, intent(out) :: file_path
            logical, intent(out) :: file_quoted
            character(len=:), allocatable, intent(out) :: status_str
            logical, intent(out) :: status_quoted
            character(len=:), allocatable, intent(out) :: form_str
            character(len=:), allocatable, intent(out) :: access_str
            character(len=:), allocatable, intent(out) :: sign_str
            character(len=:), allocatable, intent(out) :: iostat_var
            character(len=:), allocatable, intent(out) :: iomsg_var
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine parse_open_spec
        module function spec_lower(s) result(t)
            character(len=*), intent(in) :: s
            character(len=len(s)) :: t
        end function spec_lower
        module subroutine lower_open(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(open_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_open
        module subroutine open_status_operand(context, status_text, status_quoted, &
                                             status_op, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: status_text
            logical, intent(in) :: status_quoted
            type(lr_operand_desc_t), intent(out) :: status_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine open_status_operand
        module subroutine open_file_operands(context, fpath, file_quoted, data_op, &
                                             len_op, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: fpath
            logical, intent(in) :: file_quoted
            type(lr_operand_desc_t), intent(out) :: data_op
            type(lr_operand_desc_t), intent(out) :: len_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine open_file_operands
        module subroutine unit_string_operand(context, tag, text, ptr_op, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: tag
            character(len=*), intent(in) :: text
            type(lr_operand_desc_t), intent(out) :: ptr_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine unit_string_operand
        module subroutine allocate_newunit(context, nuvar, unit_op, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: nuvar
            type(lr_operand_desc_t), intent(out) :: unit_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine allocate_newunit
        module subroutine mark_unit_symbol(context, pseudo_name, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: pseudo_name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine mark_unit_symbol
        module subroutine store_io_status(context, iostat_name, iomsg_name, status_op, &
                                          error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: iostat_name
            character(len=*), intent(in) :: iomsg_name
            type(lr_operand_desc_t), intent(in) :: status_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_io_status
        module subroutine store_iostat_value(context, name, status_op, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            type(lr_operand_desc_t), intent(in) :: status_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_iostat_value
        module subroutine store_iomsg_text(context, name, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_iomsg_text
        module function runtime_iostat_operand(context, error_msg) result(status_op)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            type(lr_operand_desc_t) :: status_op
        end function runtime_iostat_operand
        module subroutine lower_close(node, context, error_msg)
            type(close_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_close
        module subroutine unit_number_operand(unit_spec, context, unit_op, error_msg)
            character(len=*), intent(in) :: unit_spec
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: unit_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine unit_number_operand
        module function unit_spec_text(unit_spec) result(plain)
            character(len=*), intent(in) :: unit_spec
            character(len=:), allocatable :: plain
        end function unit_spec_text
        module subroutine load_unit_file_ptr(unit_spec, context, fp, error_msg)
            character(len=*), intent(in) :: unit_spec
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: fp
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_unit_file_ptr
        module subroutine load_read_unit_file_ptr(unit_spec, context, fp, &
                                                  error_msg)
            character(len=*), intent(in) :: unit_spec
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: fp
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_read_unit_file_ptr
        module function is_file_unit_write(node, context) result(result_value)
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical :: result_value
        end function is_file_unit_write
        logical module function runtime_formatted_print_applies(arena, node, &
                                                                context) &
                result(applies)
            type(ast_arena_t), intent(in) :: arena
            type(print_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function runtime_formatted_print_applies
        module subroutine lower_runtime_formatted_print(arena, node_index, node, &
                                                        context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(print_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_formatted_print
        logical module function runtime_formatted_write_applies(arena, node, &
                                                                context) &
                result(applies)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function runtime_formatted_write_applies
        module subroutine lower_runtime_formatted_write(arena, node_index, node, &
                                                        context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_formatted_write
        logical module function runtime_read_applies(arena, node, context) &
                result(applies)
            type(ast_arena_t), intent(in) :: arena
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function runtime_read_applies
        module subroutine lower_runtime_read(arena, node_index, node, context, &
                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_read
        logical module function runtime_uf_write_applies(arena, node, context) &
                result(applies)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function runtime_uf_write_applies
        logical module function runtime_uf_read_applies(arena, node, context) &
                result(applies)
            type(ast_arena_t), intent(in) :: arena
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function runtime_uf_read_applies
        module subroutine lower_runtime_uf_write(arena, node, context, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_uf_write
        module subroutine lower_runtime_uf_read(arena, node, context, &
                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_uf_read
        module subroutine lower_write_file(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_write_file
        module subroutine store_write_iostat_success(node, context, error_msg)
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_write_iostat_success
        module function file_write_value_kind(arena, node_index, context) &
            result(result_value)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer :: result_value
        end function file_write_value_kind
        module subroutine lower_file_write_item(arena, node_index, fp, context, &
                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lr_operand_desc_t), intent(in) :: fp
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_file_write_item
        module subroutine lower_file_write_newline(fp, context, error_msg)
            type(lr_operand_desc_t), intent(in) :: fp
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_file_write_newline
        module subroutine lower_file_write_formatted(arena, node, fp, context, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lr_operand_desc_t), intent(in) :: fp
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_file_write_formatted
        module function fortran_fmt_to_c(fort_fmt, c_fmt, error_msg) &
            result(result_value)
            character(len=*), intent(in) :: fort_fmt
            character(len=:), allocatable, intent(out) :: c_fmt
            character(len=:), allocatable, intent(out) :: error_msg
            logical :: result_value
        end function fortran_fmt_to_c
        module subroutine read_fmt_int(s, pos, val)
            character(len=*), intent(in) :: s
            integer, intent(inout) :: pos
            integer, intent(out) :: val
        end subroutine read_fmt_int
    end interface
    ! Character-array element substring resolution lives in a typed descendant
    ! so the expression/descriptor contract is explicit instead of being
    ! hidden in the textual character-family include.
    interface
        module subroutine initialize_character_prefix_result(node, binding, &
                                                              context, error_msg)
            type(function_def_node), intent(in) :: node
            type(declaration_binding_t), intent(in) :: binding
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine initialize_character_prefix_result
        module subroutine character_prefix_host_reference(arena, node_index, &
                                                          name, procedure_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
            integer, intent(out) :: procedure_index
        end subroutine character_prefix_host_reference
        module function is_character_substring(arena, node_index, context) &
                result(is_substring)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_substring
        end function is_character_substring
        module function actual_is_character(arena, node_index, context) &
                result(is_character)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_character
        end function actual_is_character
    end interface

    interface
        module function dim_is_assumed_shape(arena, dim_index) result(is_assumed)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: dim_index
            logical :: is_assumed
        end function dim_is_assumed_shape
        module function declaration_is_assumed_shape(node, context) result(is_assumed)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical :: is_assumed
        end function declaration_is_assumed_shape
        module function declaration_is_runtime_rank1(node, context) result(is_runtime)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical :: is_runtime
        end function declaration_is_runtime_rank1
        recursive module function bound_expr_references_variable(arena, idx, context) &
                result(has_var)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            type(lowering_context_t), intent(in) :: context
            logical :: has_var
        end function bound_expr_references_variable
        module function declaration_is_runtime_local_array(node, context, value_kind) &
                result(is_local)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: value_kind
            logical :: is_local
        end function declaration_is_runtime_local_array
        module function declaration_rebinds_runtime_array_result(node, context) &
                result(is_rebind)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical :: is_rebind
        end function declaration_rebinds_runtime_array_result
        module function declaration_is_assumed_rank(node, context) result(is_rank)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical :: is_rank
        end function declaration_is_assumed_rank
        module function dim_is_assumed_size(arena, dim_index) result(is_assumed)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: dim_index
            logical :: is_assumed
        end function dim_is_assumed_size
        module function declaration_is_assumed_size(node, context) result(is_assumed)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical :: is_assumed
        end function declaration_is_assumed_size
    end interface
    interface
        module subroutine lower_block_construct(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(block_construct_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_block_construct
        module subroutine lower_do_concurrent(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(do_loop_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_do_concurrent
        module function body_has_statement_labels(arena, body_indices)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            logical :: body_has_statement_labels
        end function body_has_statement_labels
        module function is_executable_body_node(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            logical :: is_executable_body_node
        end function is_executable_body_node
        module subroutine lower_labeled_program_body(arena, body_indices, &
                                                     has_nested_program, context, &
                                                     value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            logical, intent(in) :: has_nested_program
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_labeled_program_body
        module function lower_declaration_region_node(arena, node_index, &
                                                      has_nested_program, context, &
                                                      value, error_msg) result(ok)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            logical, intent(in) :: has_nested_program
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(inout) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            logical :: ok
        end function lower_declaration_region_node
        module subroutine promote_scalars_to_memory(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine promote_scalars_to_memory
        module subroutine build_label_table(arena, exec_indices, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: exec_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine build_label_table
        module function find_label_block(context, label, found)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: label
            logical, intent(out) :: found
            integer(c_int32_t) :: find_label_block
        end function find_label_block
        module subroutine lower_labeled_executables(arena, exec_indices, context, &
                                                    value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: exec_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_labeled_executables
        recursive module subroutine lower_procedure_body(arena, body_indices, &
                                                         context, value, &
                                                         terminated, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: terminated
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_procedure_body
        module subroutine lower_goto(arena, node_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_goto
        module subroutine lower_computed_goto(arena, node_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_computed_goto
    end interface
    interface
        recursive module subroutine lower_forall(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(forall_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_forall
        module subroutine prepare_forall_snapshot(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(forall_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine prepare_forall_snapshot
        module subroutine clear_forall_snapshot(context)
            type(lowering_context_t), intent(inout) :: context
        end subroutine clear_forall_snapshot
        recursive module subroutine lower_forall_level(arena, node, level, &
                                                        context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(forall_node), intent(in) :: node
            integer, intent(in) :: level
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_forall_level
        module subroutine lower_forall_body(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(forall_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_forall_body
        module subroutine lower_forall_masked_body(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(forall_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_forall_masked_body
    end interface
    ! SELECT CASE/TYPE/RANK lowering lives in a typed descendant. Keep the
    ! entry points and class(*) allocation helper explicit so cold submodule
    ! builds do not depend on textual host association.
    interface
        module subroutine lower_select_case(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(select_case_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_select_case
        module subroutine lower_select_type(arena, node_index, context, &
                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_select_type
        module subroutine lower_select_type_default(arena, default_index, &
                                                    context, terminated, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: default_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: terminated
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_select_type_default
        module subroutine lower_select_rank(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(select_rank_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_select_rank
        module function allocate_targets_class_star(arena, node, context)
            logical :: allocate_targets_class_star
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function allocate_targets_class_star
        module subroutine lower_class_star_allocate(arena, node, context, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_class_star_allocate
        module subroutine snapshot_symbols(context, baseline, baseline_count)
            type(lowering_context_t), intent(in) :: context
            type(symbol_t), allocatable, intent(out) :: baseline(:)
            integer, intent(out) :: baseline_count
        end subroutine snapshot_symbols
        module subroutine restore_symbols(context, baseline, baseline_count)
            type(lowering_context_t), intent(inout) :: context
            type(symbol_t), intent(in) :: baseline(:)
            integer, intent(in) :: baseline_count
        end subroutine restore_symbols
        module subroutine capture_select_result(context, terminated, result)
            type(lowering_context_t), intent(in) :: context
            logical, intent(in) :: terminated
            type(branch_result_t), intent(out) :: result
        end subroutine capture_select_result
        module subroutine finish_select_merge(context, merge_block, results, &
                                              nresults, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer(c_int32_t), intent(in) :: merge_block
            type(branch_result_t), intent(in) :: results(:)
            integer, intent(in) :: nresults
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine finish_select_merge
        module subroutine select_type_capture_arm(context, baseline, &
                                                   baseline_count, terminated, &
                                                   result, captured)
            type(lowering_context_t), intent(inout) :: context
            type(symbol_t), intent(in) :: baseline(:)
            integer, intent(in) :: baseline_count
            logical, intent(in) :: terminated
            type(branch_result_t), intent(out) :: result
            logical, intent(out) :: captured
        end subroutine select_type_capture_arm
        module subroutine select_type_guard_body(arena, guard_index, body)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: guard_index
            integer, allocatable, intent(out) :: body(:)
        end subroutine select_type_guard_body
    end interface
    ! Additional intrinsic lowering lives in a typed descendant.  Keep the
    ! complete contracts here so the host implementation and cold submodule
    ! links agree without textual include fragments.
    interface
        module subroutine lower_lbound_intrinsic(arena, node, context, value, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_lbound_intrinsic
        module subroutine lower_rank_intrinsic(arena, node, context, value, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_rank_intrinsic
        module subroutine lower_ubound_intrinsic(arena, node, context, value, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_ubound_intrinsic
        module subroutine resolve_comparison_mask(arena, node_index, context, &
                                                   mask_sym, scalar_index, &
                                                   array_on_left, source_op, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: mask_sym
            integer, intent(out) :: scalar_index
            logical, intent(out) :: array_on_left
            character(len=:), allocatable, intent(out) :: source_op
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine resolve_comparison_mask
        module subroutine lower_comparison_mask_element(context, mask_sym, &
                                                         scalar_index, &
                                                         array_on_left, source_op, &
                                                         arena, linear_index, value, &
                                                         error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: mask_sym
            integer, intent(in) :: scalar_index
            logical, intent(in) :: array_on_left
            character(len=*), intent(in) :: source_op
            type(ast_arena_t), intent(in) :: arena
            integer(c_int64_t), intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_comparison_mask_element
        module subroutine real_compare_predicate(source_op, predicate, error_msg)
            character(len=*), intent(in) :: source_op
            integer(c_int), intent(out) :: predicate
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine real_compare_predicate
        module function is_logical_reduction_call(arena, node_index, context) &
            result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_call
        end function is_logical_reduction_call
        module subroutine lower_logical_array_count_intrinsic(arena, node, &
                                                              context, value, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_logical_array_count_intrinsic
        module subroutine lower_logical_array_any_intrinsic(arena, node, context, &
                                                            value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_logical_array_any_intrinsic
        module subroutine lower_logical_array_all_intrinsic(arena, node, context, &
                                                            value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_logical_array_all_intrinsic
        module subroutine try_alloc_component_mask_reduction(arena, node, context, &
                                                             is_all, handled, value, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: is_all
            logical, intent(out) :: handled
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_alloc_component_mask_reduction
        module subroutine lower_array_locate_intrinsic(arena, node, context, &
                                                        value, error_msg, want_max)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in) :: want_max
        end subroutine lower_array_locate_intrinsic
        module subroutine lower_scan_intrinsic(arena, node, context, value, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_scan_intrinsic
        module subroutine lower_verify_intrinsic(arena, node, context, value, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_verify_intrinsic
        module subroutine lower_repeat_deferred(arena, node, context, out_data, &
                                                out_length, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: out_data, out_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_repeat_deferred
        module subroutine lower_f32_real_conversion(arena, node, libm_name, &
                                                    context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            character(len=*), intent(in) :: libm_name
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_real_conversion
        module subroutine lower_f64_real_conversion(arena, node, libm_name, &
                                                    context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            character(len=*), intent(in) :: libm_name
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_real_conversion
    end interface
    interface
        module subroutine lower_associate(arena, node, node_index, context, &
                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(associate_node), intent(in) :: node
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_associate
        module subroutine bind_associate_name(arena, assoc, association_index, &
                                              scope_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(association_t), intent(in) :: assoc
            integer, intent(in) :: association_index
            integer, intent(in) :: scope_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_associate_name
        module subroutine materialize_scalar_symbol(context, &
                                                              symbol_index, &
                                                              error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_scalar_symbol
        recursive module function associate_selector_is_array(arena, node_index, &
                                                              context) result(is_arr)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_arr
        end function associate_selector_is_array
        module function associate_symbol_slot(context, binding) result(idx)
            type(lowering_context_t), intent(inout) :: context
            type(declaration_binding_t), intent(in) :: binding
            integer :: idx
        end function associate_symbol_slot
        module subroutine bind_associate_array_section(arena, slice_node, &
                                                        assoc_name, binding, &
                                                        context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_slice_node), intent(in) :: slice_node
            character(len=*), intent(in) :: assoc_name
            type(declaration_binding_t), intent(in) :: binding
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_associate_array_section
        module subroutine bind_associate_component(arena, comp_node, assoc_name, &
                                                   binding, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: comp_node
            character(len=*), intent(in) :: assoc_name
            type(declaration_binding_t), intent(in) :: binding
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_associate_component
        module subroutine bind_associate_alloc_array_component(arena, comp_node, &
                                                               assoc_name, binding, &
                                                               context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: comp_node
            character(len=*), intent(in) :: assoc_name
            type(declaration_binding_t), intent(in) :: binding
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_associate_alloc_array_component
    end interface
    ! IF/ELSE IF branch merging and PAUSE lowering live in a typed descendant.
    ! Keep each procedure's ancestor contract explicit so cold submodule builds
    ! do not rely on textual host association.
    interface
        module subroutine lower_if(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(if_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_if
        recursive module subroutine lower_if_arm(arena, node, elseif_index, &
                                                  else_indices, context, value, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(if_node), intent(in) :: node
            integer, intent(in) :: elseif_index
            integer, intent(in) :: else_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_if_arm
        module subroutine snapshot_branch_result(context, result)
            type(lowering_context_t), intent(in) :: context
            type(branch_result_t), intent(out) :: result
        end subroutine snapshot_branch_result
        module subroutine lower_if_branch(arena, node_indices, block_id, &
                                          merge_block, context, value, result, &
                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_indices(:)
            integer(c_int32_t), intent(in) :: block_id
            integer(c_int32_t), intent(in) :: merge_block
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            type(branch_result_t), intent(out) :: result
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_if_branch
        module subroutine merge_branch_symbols(context, then_result, &
                                               else_result, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(branch_result_t), intent(in) :: then_result
            type(branch_result_t), intent(in) :: else_result
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine merge_branch_symbols
        module subroutine enter_loop_state(arena, body_indices, context, &
                                           targets, entry_symbols)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            type(lowering_context_t), intent(inout) :: context
            integer, allocatable, intent(out) :: targets(:)
            type(symbol_t), allocatable, intent(out) :: entry_symbols(:)
        end subroutine enter_loop_state
        module subroutine leave_loop_state(context, targets, entry_symbols, &
                                           error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: targets(:)
            type(symbol_t), intent(in) :: entry_symbols(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine leave_loop_state
        module subroutine merge_symbol_value(context, then_result, else_result, &
                                             index, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(branch_result_t), intent(in) :: then_result
            type(branch_result_t), intent(in) :: else_result
            integer, intent(in) :: index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine merge_symbol_value
        module function same_operand(lhs, rhs)
            type(lr_operand_desc_t), intent(in) :: lhs
            type(lr_operand_desc_t), intent(in) :: rhs
            logical :: same_operand
        end function same_operand
        module subroutine lower_pause(node, context, error_msg)
            type(pause_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_pause
        module subroutine lower_single_image_inquiry(arena, node, context, value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_single_image_inquiry
        module subroutine emit_cobound_print_items(arena, expr_index, context, &
                                                   handled, empty, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled, empty
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_cobound_print_items
        module subroutine define_image_selector_stats(arena, node_index, &
                                                      context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_image_selector_stats
        module subroutine lower_image_control(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(image_control_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_image_control
        module subroutine lower_collective_call(arena, name, arg_indices, &
                                                context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_collective_call
        module subroutine lower_atomic_call(arena, name, arg_indices, context, &
                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_atomic_call
    end interface
    ! WHERE and whole-array elemental helpers are defined in a typed
    ! descendant. Keep the contracts explicit: ancestor lowering calls
    ! several of these helpers directly, and GCC 14 otherwise gives the
    ! cold submodule references local linkage.
    interface
        module subroutine lower_where_stmt(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(where_stmt_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_where_stmt
        module subroutine lower_where_construct(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(where_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_where_construct
        module subroutine lower_where_mask_element(arena, mask_index, &
                                                   linear_index, context, cond, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: mask_index
            integer, intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: cond
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_where_mask_element
        module subroutine lower_elementwise_scalar_operand(arena, node_index, &
                                                           target_symbol_index, &
                                                           context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: target_symbol_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_elementwise_scalar_operand
        module function is_elemental_real_call(arena, node_index) result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            logical :: is_call
        end function is_elemental_real_call
        module subroutine lower_elementwise_elemental_call(arena, node_index, &
                                                           target_symbol_index, &
                                                           linear_index, context, &
                                                           value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_elementwise_elemental_call
        module function is_elemental_user_call(arena, node_index, context) &
            result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_call
        end function is_elemental_user_call
        module subroutine lower_elementwise_user_call(arena, node_index, &
                                                      target_symbol_index, &
                                                      linear_index, context, value, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_elementwise_user_call
        module subroutine lower_elementwise_type_bound_user_call(arena, node_index, &
                                                                 target_symbol_index, &
                                                                 linear_index, context, &
                                                                 value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_elementwise_type_bound_user_call
        module function is_elemental_minmax_call(arena, node_index) result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            logical :: is_call
        end function is_elemental_minmax_call
        module subroutine lower_elementwise_minmax_call(arena, node_index, &
                                                        target_symbol_index, &
                                                        linear_index, context, value, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_elementwise_minmax_call
    end interface
    ! General array-expression reductions and NORM2 are implemented in their
    ! own typed descendant.  Keep every procedure contract explicit so cold
    ! submodule builds do not rely on textual include host association.
    interface
        recursive module function reduction_arg_extent(arena, node_index, context, &
                                                       vk, extent) result(ok)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: vk
            integer, intent(out) :: extent
            logical :: ok
        end function reduction_arg_extent
        recursive module function reduction_expression_has_kind(arena, node_index, &
                                                                 context, vk) result(has)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: vk
            logical :: has
        end function reduction_expression_has_kind
        module function reduction_expression_is_abs_call(arena, node_index) &
                result(is_abs)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            logical :: is_abs
        end function reduction_expression_is_abs_call
        recursive module subroutine lower_runtime_reduction_mask(arena, &
                node_index, linear_index, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lr_operand_desc_t), intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_reduction_mask
        module subroutine lower_runtime_general_expr_reduction(arena, arg_index, &
                vk, context, value, error_msg, reduction_name, mask_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: arg_index, vk
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in) :: reduction_name
            integer, intent(in), optional :: mask_index
        end subroutine lower_runtime_general_expr_reduction
        module function is_merge_call(arena, node_index, context) result(is_merge)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_merge
        end function is_merge_call
        module subroutine resolve_merge_arguments(arena, node, indices, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(out) :: indices(3)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine resolve_merge_arguments
        recursive integer module function merge_value_kind(arena, node, &
                                                          context) result(vk)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function merge_value_kind
        module subroutine lower_merge_call(arena, node, vk, context, value, &
                                           error_msg, target_symbol, linear_index)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: vk
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: target_symbol, linear_index
        end subroutine lower_merge_call
        module subroutine lower_reduction_scalar(arena, node_index, vk, context, &
                                                 value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: vk
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_reduction_scalar
        module subroutine lower_general_expr_reduction(arena, arg_index, extent, &
                vk, context, value, error_msg, reduction_name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: arg_index
            integer, intent(in) :: extent
            integer, intent(in) :: vk
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in) :: reduction_name
        end subroutine lower_general_expr_reduction
        module subroutine alloc_array_result_kind(arena, context, name, elem_kind, &
                                                   rank, ok)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer, intent(out) :: elem_kind
            integer, intent(out) :: rank
            logical, intent(out) :: ok
        end subroutine alloc_array_result_kind
        module subroutine alloc_array_result_call_info(arena, value_index, context, &
                                                        elem_kind, rank, ok)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: elem_kind
            integer, intent(out) :: rank
            logical, intent(out) :: ok
        end subroutine alloc_array_result_call_info
        module subroutine lower_alloc_call_reduction(arena, node, context, value, &
                                                      error_msg, reduction_name)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in) :: reduction_name
        end subroutine lower_alloc_call_reduction
        module subroutine emit_norm2_from_elements(context, vk, elems, value, &
                                                    error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(in) :: elems(:)
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_norm2_from_elements
        module subroutine lower_symbol_norm2(context, source_index, array_size, &
                                             value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: source_index
            integer, intent(in) :: array_size
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_symbol_norm2
        module subroutine lower_section_norm2(info, total, context, value, error_msg)
            type(array_section_info_t), intent(in) :: info
            integer(c_int64_t), intent(in) :: total
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_section_norm2
    end interface
    interface
        logical module function is_alloc_array_result_call(arena, value_index, &
                                                            context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(in) :: context
        end function is_alloc_array_result_call
        module subroutine lower_alloc_array_result_assignment(arena, &
                                                               value_index, &
                                                               dest_symbol_index, &
                                                               context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index, dest_symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_alloc_array_result_assignment
        integer module function alloc_array_result_static_size(arena, context, &
                                                                name) result(static_size)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function alloc_array_result_static_size
        module subroutine collect_lazy_specializations(arena, root_index, &
                                                       context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_lazy_specializations
        module subroutine reject_monomorphized_call(context, call_name, &
                                                    line, column, error_msg)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: call_name
            integer, intent(in) :: line, column
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reject_monomorphized_call
    end interface
    interface
        logical module function is_internal_write(node, context)
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_internal_write
        module subroutine emit_blank_pad_string(context, &
                                                buflen, &
                                                src_ptr, &
                                                dest_ptr, &
                                                error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: buflen
            type(lr_operand_desc_t), intent(in) :: src_ptr, dest_ptr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_blank_pad_string
        logical module function is_compound_only_descriptor(format_body)
            character(len=*), intent(in) :: format_body
        end function is_compound_only_descriptor
        module subroutine lower_internal_write(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_internal_write
    end interface
    interface
        logical module function is_io_implied_do_item(arena, item_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: item_index
        end function is_io_implied_do_item
        recursive module subroutine emit_io_implied_do_print_items(arena, &
                                                                   item_index, &
                                                                   context, &
                                                                   handled, &
                                                                   error_msg, &
                                                                   prev_is_char)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: item_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(inout), optional :: prev_is_char
        end subroutine emit_io_implied_do_print_items
        recursive module subroutine emit_array_constructor_implied_do_print_items(arena, &
                                                                                  ctor, &
                                                                                  context, &
                                                                                  handled, &
                                                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_literal_node), intent(in) :: ctor
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_constructor_implied_do_print_items
        module subroutine bind_io_implied_do_var(context, &
                                                 var_name, &
                                                 vsym, &
                                                 created_temp, &
                                                 saved_sym)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: var_name
            integer, intent(out) :: vsym
            logical, intent(out) :: created_temp
            type(symbol_t), intent(out) :: saved_sym
        end subroutine bind_io_implied_do_var
        module subroutine release_io_implied_do_var(context, &
                                                    vsym, &
                                                    created_temp, &
                                                    saved_sym)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vsym
            logical, intent(in) :: created_temp
            type(symbol_t), intent(in) :: saved_sym
        end subroutine release_io_implied_do_var
    end interface
    interface
        logical module function is_internal_read(node, context)
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_internal_read
        module subroutine lower_internal_read(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_internal_read
    end interface
    interface
        module subroutine check_io_spec_types(spec, context, error_msg)
            character(len=*), intent(in) :: spec
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_io_spec_types
        logical module function is_character_io_spec(kw) result(is_char)
            character(len=*), intent(in) :: kw
        end function is_character_io_spec
        logical module function noncharacter_io_value(val) result(bad)
            character(len=*), intent(in) :: val
        end function noncharacter_io_value
        logical module function noncharacter_io_identifier(val, context) result(bad)
            character(len=*), intent(in) :: val
            type(lowering_context_t), intent(in) :: context
        end function noncharacter_io_identifier
        module function io_spec_upper(s) result(t)
            character(len=*), intent(in) :: s
            character(len=len(s)) :: t
        end function io_spec_upper
        module subroutine check_io_control_source(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_io_control_source
        logical module function is_boz_digits(text, radix) result(ok)
            character(len=*), intent(in) :: text
            character, intent(in) :: radix
        end function is_boz_digits
        integer module function io_top_level_equals(text) result(eqp)
            character(len=*), intent(in) :: text
        end function io_top_level_equals
        logical module function io_value_is_array(val) result(is_array)
            character(len=*), intent(in) :: val
        end function io_value_is_array
        logical module function io_value_nondefault_kind(val) result(bad)
            character(len=*), intent(in) :: val
        end function io_value_nondefault_kind
        logical module function io_text_is_integer(text) result(is_int)
            character(len=*), intent(in) :: text
        end function io_text_is_integer
        integer module function io_paren_balance(text) result(balance)
            character(len=*), intent(in) :: text
        end function io_paren_balance
        logical module function is_dec_io_spec(name) result(is_dec)
            character(len=*), intent(in) :: name
        end function is_dec_io_spec
        module subroutine check_namelist_transfers(arena, source, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: source
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_namelist_transfers
        logical module function namelist_source_has_group(source, name) result(has_group)
            character(len=*), intent(in) :: source
            character(len=*), intent(in) :: name
        end function namelist_source_has_group
        recursive logical module function namelist_type_needs_dtio(arena, &
                                                                   source, &
                                                                   name, &
                                                                   depth)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: source
            character(len=*), intent(in) :: name
            integer, intent(in) :: depth
        end function namelist_type_needs_dtio
        recursive logical module function namelist_source_type_needs_dtio(source, &
                                                                          name, &
                                                                          depth)
            character(len=*), intent(in) :: source
            character(len=*), intent(in) :: name
            integer, intent(in) :: depth
        end function namelist_source_type_needs_dtio
        logical module function namelist_type_header_names(low, name) result(is_header)
            character(len=*), intent(in) :: low
            character(len=*), intent(in) :: name
        end function namelist_type_header_names
    end interface
    interface
        module subroutine lower_print_expression_value(arena, &
                                                       node_index, &
                                                       context, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_expression_value
        integer module function array_access_value_kind(node, context) result(value_kind)
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function array_access_value_kind
        integer module function component_element_access_kind(arena, &
                                                              node, &
                                                              context)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function component_element_access_kind
        module subroutine lower_print_char_expr(arena, node_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_char_expr
        module subroutine emit_formatted_character_array_expression(arena, &
                                                                    node_index, &
                                                                    context, &
                                                                    fmt_id, &
                                                                    handled, &
                                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer(c_int32_t), intent(in) :: fmt_id
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_formatted_character_array_expression
        module subroutine lower_print_logical_value(context, value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_logical_value
    end interface
    interface
        logical module function is_stdout_write(node)
            type(write_statement_node), intent(in) :: node
        end function is_stdout_write
        logical module function unit_spec_is_output_unit(unit_spec)
            character(len=*), intent(in) :: unit_spec
        end function unit_spec_is_output_unit
        logical module function is_stdin_read(node)
            type(read_statement_node), intent(in) :: node
        end function is_stdin_read
        module subroutine lower_write_stdout(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_write_stdout
        module subroutine lower_read_stdin(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_read_stdin
    end interface
    interface
        module subroutine lower_scalar_allocatable_declaration(node, &
                                                               context, &
                                                               value_kind, &
                                                               error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_scalar_allocatable_declaration
        module subroutine lower_allocate_scalar(symbol_index, context, error_msg)
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocate_scalar
        module subroutine declare_scalar_allocatable_derived(context, &
                                                             node, &
                                                             derived_type_index, &
                                                             error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(declaration_node), intent(in) :: node
            integer, intent(in) :: derived_type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine declare_scalar_allocatable_derived
        module subroutine lower_allocate_scalar_derived(symbol_index, &
                                                        context, &
                                                        error_msg, &
                                                        dynamic_type_index)
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: dynamic_type_index
        end subroutine lower_allocate_scalar_derived
        module subroutine lower_deallocate_scalar(symbol_index, context, error_msg)
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_deallocate_scalar
        module subroutine lower_scalar_allocate_mold_source(arena, &
                                                            node, &
                                                            target_sym, &
                                                            context, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            integer, intent(in) :: target_sym
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_scalar_allocate_mold_source
    end interface
    interface
        logical module function is_submodule_unit(node_type)
            character(len=*), intent(in) :: node_type
        end function is_submodule_unit
        logical module function module_node_defined(arena, name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function module_node_defined
        logical module function submodule_body_restates_signature(arena, &
                                                                  proc_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: proc_index
        end function submodule_body_restates_signature
        integer module function fmod_procedure_index(info, name) result(idx)
            type(module_info_t), intent(in) :: info
            character(len=*), intent(in) :: name
        end function fmod_procedure_index
        module function field_text(text) result(out)
            character(len=:), allocatable, intent(in) :: text
            character(len=:), allocatable :: out
        end function field_text
        integer module function find_module_interface_procedure(arena, &
                                                                parent_module, &
                                                                name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: parent_module
            character(len=*), intent(in) :: name
        end function find_module_interface_procedure
        module subroutine get_submodule_body_info(arena, &
                                                  node_index, &
                                                  name, &
                                                  parent_module, &
                                                  declaration_indices, &
                                                  procedure_indices, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name, parent_module
            integer, allocatable, intent(out) :: declaration_indices(:)
            integer, allocatable, intent(out) :: procedure_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine get_submodule_body_info
        module subroutine register_one_submodule_procedures(arena, &
                                                            submodule_index, &
                                                            context, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: submodule_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_one_submodule_procedures
        module subroutine lower_one_submodule_procedures(arena, &
                                                         submodule_index, &
                                                         context, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: submodule_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_one_submodule_procedures
    end interface
    interface
        logical module function declaration_is_collectable(arena, &
                                                           node_index, &
                                                           node)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(declaration_node), intent(in) :: node
        end function declaration_is_collectable
        integer module function value_kind_type_kind(value_kind) result(type_kind)
            integer, intent(in) :: value_kind
        end function value_kind_type_kind
        logical module function same_declaration_identity(lhs, rhs) result(same)
            type(declaration_record_t), intent(in) :: lhs
            type(declaration_record_t), intent(in) :: rhs
        end function same_declaration_identity
        logical module function same_declaration_metadata(lhs, rhs) result(same)
            type(declaration_record_t), intent(in) :: lhs
            type(declaration_record_t), intent(in) :: rhs
        end function same_declaration_metadata
        integer module function find_declaration_record(context, binding) result(index)
            type(lowering_context_t), intent(in) :: context
            type(declaration_binding_t), intent(in) :: binding
        end function find_declaration_record
        logical module function is_intrinsic_type_spec(text)
            character(len=*), intent(in) :: text
        end function is_intrinsic_type_spec
        module subroutine resolve_kind_parameter_value(context, &
                                                       kind_spec, &
                                                       resolved, &
                                                       value, &
                                                       reference_index)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: kind_spec
            logical, intent(out) :: resolved
            integer(c_int64_t), intent(out) :: value
            integer, intent(in), optional :: reference_index
        end subroutine resolve_kind_parameter_value
        logical module function is_integer_literal_text(text) result(is_literal)
            character(len=*), intent(in) :: text
        end function is_integer_literal_text
        module subroutine apply_lazy_real_kind(context, type_kind, has_kind, kind_value)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_kind
            logical, intent(in) :: has_kind
            integer, intent(inout) :: kind_value
        end subroutine apply_lazy_real_kind
        logical module function lazy_defaults_active(context) result(active)
            type(lowering_context_t), intent(in), optional :: context
        end function lazy_defaults_active
        logical module function resolve_selected_real_kind_spec(kind_spec, kind_value)
            character(len=*), intent(in) :: kind_spec
            integer(c_int64_t), intent(out) :: kind_value
        end function resolve_selected_real_kind_spec
        module subroutine integer_kind_to_value_kind(kind_spec, &
                                                     line, &
                                                     column, &
                                                     value_kind, &
                                                     error_msg, &
                                                     context, &
                                                     reference_index)
            character(len=*), intent(in) :: kind_spec
            integer, intent(in) :: line, column
            integer, intent(out) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            type(lowering_context_t), intent(in), optional :: context
            integer, intent(in), optional :: reference_index
        end subroutine integer_kind_to_value_kind
        module subroutine check_float_kind_supported(base, &
                                                     kind_spec, &
                                                     line, &
                                                     column, &
                                                     error_msg, &
                                                     context, &
                                                     reference_index)
            character(len=*), intent(in) :: base
            character(len=*), intent(in) :: kind_spec
            integer, intent(in) :: line, column
            character(len=:), allocatable, intent(out) :: error_msg
            type(lowering_context_t), intent(in), optional :: context
            integer, intent(in), optional :: reference_index
        end subroutine check_float_kind_supported
        logical module function real_kind_is_f64(kind_spec, context, reference_index)
            character(len=*), intent(in) :: kind_spec
            type(lowering_context_t), intent(in), optional :: context
            integer, intent(in), optional :: reference_index
        end function real_kind_is_f64
        module subroutine lower_nonint_constant_declaration(node, &
                                                            context, &
                                                            value_kind, &
                                                            error_msg, &
                                                            reference_index)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: reference_index
        end subroutine lower_nonint_constant_declaration
        logical module function complex_kind_is_c8(kind_spec, context, reference_index)
            character(len=*), intent(in) :: kind_spec
            type(lowering_context_t), intent(in), optional :: context
            integer, intent(in), optional :: reference_index
        end function complex_kind_is_c8
        module subroutine lower_constant_declaration(node, &
                                                     context, &
                                                     value_kind, &
                                                     error_msg, &
                                                     reference_index)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: reference_index
        end subroutine lower_constant_declaration
        recursive module subroutine type_name_value_kind(type_name, &
                                                         line, &
                                                         column, &
                                                         value_kind, &
                                                         error_msg, &
                                                         context, &
                                                         reference_index)
            character(len=*), intent(in) :: type_name
            integer, intent(in) :: line, column
            integer, intent(out) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            type(lowering_context_t), intent(in), optional :: context
            integer, intent(in), optional :: reference_index
        end subroutine type_name_value_kind
        integer module function declaration_metadata_value_kind(type_kind, &
                                                                kind_value, &
                                                                type_name, &
                                                                context, &
                                                                line, &
                                                                column, &
                                                                derived_name)
            integer, intent(in) :: type_kind
            integer, intent(in) :: kind_value
            character(len=*), intent(in) :: type_name
            type(lowering_context_t), intent(in), optional :: context
            integer, intent(in), optional :: line, column
            character(len=*), intent(in), optional :: derived_name
        end function declaration_metadata_value_kind
        module subroutine declaration_value_kind(node, &
                                                 value_kind, &
                                                 error_msg, &
                                                 context, &
                                                 reference_index)
            type(declaration_node), intent(in) :: node
            integer, intent(out) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            type(lowering_context_t), intent(in), optional :: context
            integer, intent(in), optional :: reference_index
        end subroutine declaration_value_kind
        module subroutine collect_resolved_declarations(arena, &
                                                        root_index, &
                                                        context, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_resolved_declarations
    end interface
    interface
        module function emit_or_add1(context, len64) result(size_op)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: len64
            type(lr_operand_desc_t) :: size_op
        end function emit_or_add1
        module subroutine ptr_plus_i32(context, base, offset_i32, result, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: base
            type(lr_operand_desc_t), intent(in) :: offset_i32
            type(lr_operand_desc_t), intent(out) :: result
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine ptr_plus_i32
        module subroutine char_equals(context, &
                                      a_data, &
                                      a_len, &
                                      b_data, &
                                      b_len, &
                                      result, &
                                      error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: a_data, a_len, b_data, b_len
            type(lr_operand_desc_t), intent(out) :: result
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine char_equals
        module subroutine char_compare(context, &
                                       a_data, &
                                       a_len, &
                                       b_data, &
                                       b_len, &
                                       cmp, &
                                       error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: a_data, a_len, b_data, b_len
            type(lr_operand_desc_t), intent(out) :: cmp
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine char_compare
        module subroutine lower_index_intrinsic(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_index_intrinsic
        recursive module subroutine concat_char_operands(arena, &
                                                         node_index, &
                                                         context, &
                                                         out_data, &
                                                         out_length, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: out_data
            type(lr_operand_desc_t), intent(out) :: out_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine concat_char_operands
        module subroutine concat_character_operands(context, &
                                                    left_data, &
                                                    left_length, &
                                                    right_data, &
                                                    right_length, &
                                                    out_data, &
                                                    out_length, &
                                                    error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: left_data, left_length
            type(lr_operand_desc_t), intent(in) :: right_data, right_length
            type(lr_operand_desc_t), intent(out) :: out_data, out_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine concat_character_operands
        module subroutine compute_len_trim(context, data_ptr, length, value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: data_ptr
            type(lr_operand_desc_t), intent(in) :: length
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine compute_len_trim
        module subroutine lower_adjust_deferred(arena, &
                                                node, &
                                                context, &
                                                left, &
                                                out_data, &
                                                out_length, &
                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: left
            type(lr_operand_desc_t), intent(out) :: out_data
            type(lr_operand_desc_t), intent(out) :: out_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_adjust_deferred
        module subroutine lower_trim_deferred(arena, &
                                              node, &
                                              context, &
                                              out_data, &
                                              out_length, &
                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: out_data
            type(lr_operand_desc_t), intent(out) :: out_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_trim_deferred
        module subroutine lower_i32_len_trim_intrinsic(arena, &
                                                       node, &
                                                       context, &
                                                       value, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_len_trim_intrinsic
    end interface
    interface
        logical module function dummy_is_character(arena, body_indices, param_name)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_is_character
        logical module function dummy_char_is_writable(arena, body_indices, param_name)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_char_is_writable
        logical module function dummy_is_class_star(arena, body_indices, param_name)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_is_class_star
        logical module function dummy_is_assumed_rank(arena, body_indices, param_name)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_is_assumed_rank
        logical module function dummy_is_allocatable_array(arena, &
                                                           body_indices, &
                                                           param_name)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_is_allocatable_array
        logical module function fn_return_type_is_i64(node) result(is_i64)
            type(function_def_node), intent(in) :: node
        end function fn_return_type_is_i64
        logical module function declaration_names_entity(decl, name) result(names_it)
            type(declaration_node), intent(in) :: decl
            character(len=*), intent(in) :: name
        end function declaration_names_entity
        integer module function parameter_entry_value_kind(arena, &
                                                           param_index, &
                                                           context) result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: param_index
            type(lowering_context_t), intent(in), optional :: context
        end function parameter_entry_value_kind
        module function procedure_emit_name(fortran_name, bind_c_clause) result(emit_name)
            character(len=*), intent(in) :: fortran_name
            character(len=:), allocatable, intent(in) :: bind_c_clause
            character(len=:), allocatable :: emit_name
        end function procedure_emit_name
        logical module function procedure_node_named(arena, node_index, fortran_name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: fortran_name
        end function procedure_node_named
        module function module_procedure_mangled(module_name, proc_name) result(mangled)
            character(len=*), intent(in) :: module_name, proc_name
            character(len=:), allocatable :: mangled
        end function module_procedure_mangled
        module function module_variable_global_name(arena, var_idx, &
                                                    module_name, var_name) &
                result(name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            character(len=*), intent(in) :: module_name, var_name
            character(len=:), allocatable :: name
        end function module_variable_global_name
        logical module function procedure_scope_is(arena, &
                                                   procedure_node_index, &
                                                   scope_index) result(is_nested)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: procedure_node_index
            integer, intent(in) :: scope_index
        end function procedure_scope_is
        integer module function containing_program_or_module(arena, &
                                                             procedure_node_index) result(unit_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: procedure_node_index
        end function containing_program_or_module
        integer module function enclosing_procedure_node(arena, &
                                                         procedure_node_index) result(scope_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: procedure_node_index
        end function enclosing_procedure_node
        integer module function containing_procedure_node(arena, &
                                                          node_index) result(scope_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function containing_procedure_node
        logical module function procedure_is_internal(arena, &
                                                      procedure_node_index) result(is_internal)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: procedure_node_index
        end function procedure_is_internal
        logical module function binding_scope_is_module(arena, &
                                                        scope_index) result(is_module)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: scope_index
        end function binding_scope_is_module
        integer module function procedure_value_kind(context, &
                                                     node_index) result(value_kind)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: node_index
        end function procedure_value_kind
        logical module function is_bind_c_scalar_result_kind(value_kind)
            integer, intent(in) :: value_kind
        end function is_bind_c_scalar_result_kind
        module subroutine split_alt_return_args(arena, arg_indices, alt_labels)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(inout) :: arg_indices(:)
            integer, allocatable, intent(out) :: alt_labels(:)
        end subroutine split_alt_return_args
        module subroutine emit_alt_return_call(arena, &
                                               node_index, &
                                               emit_name, &
                                               args, &
                                               alt_labels, &
                                               copyback_indices, &
                                               context, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: emit_name
            type(lr_operand_desc_t), intent(in) :: args(:)
            integer, intent(in) :: alt_labels(:)
            integer, intent(in) :: copyback_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_alt_return_call
        module subroutine lower_alternate_return(arena, node_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_alternate_return
        integer module function alt_return_slot_count(arena, param_indices) result(count)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
        end function alt_return_slot_count
        module subroutine parameter_name(arena, node_index, name, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine parameter_name
        module subroutine ensure_function_names_capacity(context, required_index)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: required_index
        end subroutine ensure_function_names_capacity
        module subroutine ensure_derived_types_capacity(context, required_index)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: required_index
        end subroutine ensure_derived_types_capacity
        integer module function arg_intent_code(token) result(code)
            character(len=*), intent(in) :: token
        end function arg_intent_code
        logical module function callee_dummy_char_writable(arena, callee_name, param_pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_char_writable
        logical module function callee_dummy_is_class_star(arena, callee_name, param_pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_class_star
        module subroutine callee_dummy_declared_derived_type(arena, &
                                                             callee_name, &
                                                             param_pos, &
                                                             want_class, &
                                                             type_name, &
                                                             want_allocatable)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            logical, intent(in) :: want_class
            character(len=:), allocatable, intent(out) :: type_name
            logical, intent(in), optional :: want_allocatable
        end subroutine callee_dummy_declared_derived_type
        logical module function dummy_is_array(arena, body_indices, param_name)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_is_array
        logical module function callee_dummy_is_assumed_rank(arena, &
                                                             callee_name, &
                                                             param_pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_assumed_rank
        logical module function callee_dummy_is_allocatable_array(arena, &
                                                                  callee_name, &
                                                                  param_pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_allocatable_array
        logical module function param_at_is_character(arena, &
                                                      param_indices, &
                                                      body_indices, &
                                                      param_pos) result(is_char)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            integer, intent(in) :: param_pos
        end function param_at_is_character
        integer module function assumed_rank_dummy_value_kind(arena, &
                                                              param_indices, &
                                                              body_indices, &
                                                              param_pos, &
                                                              context) result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            integer, intent(in) :: param_pos
            type(lowering_context_t), intent(in) :: context
        end function assumed_rank_dummy_value_kind
        integer module function param_at_value_kind(arena, &
                                                    param_indices, &
                                                    body_indices, &
                                                    param_pos, &
                                                    context) result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            integer, intent(in) :: param_pos
            type(lowering_context_t), intent(in), optional :: context
        end function param_at_value_kind
        module function nested_procedure_emit_name(arena, &
                                                   procedure_node_index, &
                                                   fortran_name, &
                                                   bind_c_clause) result(emit_name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: procedure_node_index
            character(len=*), intent(in) :: fortran_name
            character(len=:), allocatable, intent(in) :: bind_c_clause
            character(len=:), allocatable :: emit_name, base_name
        end function nested_procedure_emit_name
        integer module function visible_nested_procedure_node(context, name) result(index)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function visible_nested_procedure_node
        logical module function procedure_same_host_unit(arena, &
                                                         procedure_node_index, &
                                                         reference_node_index) result(same)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: procedure_node_index
            integer, intent(in) :: reference_node_index
        end function procedure_same_host_unit
        logical module function procedure_is_internal_body(arena, &
                                                           procedure_node_index) result(is_internal)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: procedure_node_index
        end function procedure_is_internal_body
        logical module function is_bind_c_direct_value_kind(value_kind)
            integer, intent(in) :: value_kind
        end function is_bind_c_direct_value_kind
        module subroutine collect_param_names(arena, param_indices, names, count)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            character(len=64), allocatable, intent(inout) :: names(:)
            integer, intent(out) :: count
        end subroutine collect_param_names
        logical module function callee_dummy_is_array(arena, callee_name, param_pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_array
        logical module function callee_dummy_is_character(arena, callee_name, param_pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_character
        integer module function visible_same_unit_procedure_node(context, &
                                                                 name) result(index)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function visible_same_unit_procedure_node
        logical module function begin_bind_c_procedure(arena, &
                                                       name, &
                                                       result_kind, &
                                                       param_indices, &
                                                       body_indices, &
                                                       context, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(in) :: result_kind
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end function begin_bind_c_procedure
        integer module function callee_dummy_value_kind(arena, &
                                                        callee_name, &
                                                        param_pos, &
                                                        context) result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            type(lowering_context_t), intent(in), optional :: context
        end function callee_dummy_value_kind
        integer module function callee_dummy_assumed_rank_value_kind(arena, &
                                                                     callee_name, &
                                                                     param_pos, &
                                                                     context) result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            type(lowering_context_t), intent(in) :: context
        end function callee_dummy_assumed_rank_value_kind
        module function call_emit_name(arena, &
                                       fortran_name, &
                                       current_context) result(emit_name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: fortran_name
            type(lowering_context_t), intent(in), optional :: current_context
            character(len=:), allocatable :: emit_name, module_name, bind_c_clause
        end function call_emit_name
        module subroutine define_reference_parameters(arena, &
                                                      param_indices, &
                                                      context, &
                                                      error_msg, &
                                                      body_indices, &
                                                      param_offset, &
                                                      return_value_kind, &
                                                      external_abi)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            integer, allocatable, intent(in), optional :: body_indices(:)
            integer, intent(in), optional :: param_offset
            integer, intent(in), optional :: return_value_kind
            logical, intent(in), optional :: external_abi
        end subroutine define_reference_parameters
        module subroutine callee_dummy_names(arena, context, callee_name, names, count)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: callee_name
            character(len=64), allocatable, intent(out) :: names(:)
            integer, intent(out) :: count
        end subroutine callee_dummy_names
        module subroutine callee_dummy_contracts(arena, &
                                                 context, &
                                                 callee_name, &
                                                 param_pos, &
                                                 is_optional, &
                                                 is_value, &
                                                 intent_code, &
                                                 callee_bind_c)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            logical, intent(out) :: is_optional
            logical, intent(out) :: is_value
            integer, intent(out) :: intent_code
            logical, intent(out), optional :: callee_bind_c
        end subroutine callee_dummy_contracts
        module subroutine lower_void_subroutine(arena, &
                                                node, &
                                                parent_context, &
                                                error_msg, &
                                                emit_name_override, &
                                                procedure_node_index)
            type(ast_arena_t), intent(in) :: arena
            type(subroutine_def_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: parent_context
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: emit_name_override
            integer, intent(in), optional :: procedure_node_index
        end subroutine lower_void_subroutine
    end interface
    interface
        logical module function is_declared_scalar_array_element_target(arena, &
                                                                        target_index, &
                                                                        context) result(is_target)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: target_index
            type(lowering_context_t), intent(in) :: context
        end function is_declared_scalar_array_element_target
        logical module function component_access_is_scalar_derived_pointer(arena, &
                                                                           access_index, &
                                                                           context) result(is_ptr)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(in) :: context
        end function component_access_is_scalar_derived_pointer
        logical module function component_access_is_alloc_array_target(arena, &
                                                                       access_index, &
                                                                       context) result(is_target)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(in) :: context
        end function component_access_is_alloc_array_target
        logical module function target_outlives_procedure(symbol) result(outlives)
            type(symbol_t), intent(in) :: symbol
        end function target_outlives_procedure
        logical module function data_pointer_result_call(arena, &
                                                         node_index, &
                                                         context) result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function data_pointer_result_call
        integer module function data_pointer_result_kind(context, &
                                                         name) result(pointee_kind)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function data_pointer_result_kind
        logical module function promote_inferred_data_pointer(context, symbol_index)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
        end function promote_inferred_data_pointer
        module subroutine lower_c_funloc(arena, arg_indices, context, value, &
                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_funloc
        module subroutine lower_c_f_procpointer(arena, arg_indices, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_f_procpointer
        logical module function is_proc_pointer_call(context, name) result(ok)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_proc_pointer_call
        module subroutine resolve_proc_pointer_callee_name(arena, ptr_name, callee_name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: ptr_name
            character(len=:), allocatable, intent(out) :: callee_name
        end subroutine resolve_proc_pointer_callee_name
        integer module function proc_pointer_interface_function(arena, ptr_name) &
                result(fn_index)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: ptr_name
        end function proc_pointer_interface_function
        logical module function proc_pointer_has_c_abi(arena, ptr_name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: ptr_name
        end function proc_pointer_has_c_abi
        integer module function proc_pointer_result_kind(arena, context, ptr_name) &
                result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: ptr_name
        end function proc_pointer_result_kind
        logical module function is_proc_pointer_component_access(arena, &
                                                                 node_index, &
                                                                 context) result(is_proc)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_proc_pointer_component_access
        module subroutine proc_target_address(arena, node_index, context, &
                                              ptr_value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: ptr_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine proc_target_address
        logical module function pointer_target_is_null(arena, node_index) result(is_null)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function pointer_target_is_null
        logical module function is_data_pointer_component_access(arena, &
                                                                 node_index, &
                                                                 context) result(is_ptr)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_data_pointer_component_access
        module subroutine lower_c_f_strpointer(arena, arg_indices, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_c_f_strpointer
        module subroutine lower_pointer_target_array(node, context, value_kind, error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_pointer_target_array
        module subroutine lower_proc_pointer_declaration(node, context, error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_proc_pointer_declaration
        module subroutine lower_i32_proc_ptr_call(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_proc_ptr_call
        module subroutine lower_void_proc_ptr_call(arena, node_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_void_proc_ptr_call
        logical module function associated_uses_proc_component(arena, &
                                                               arg_indices, &
                                                               context) result(uses)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(in) :: context
        end function associated_uses_proc_component
        module subroutine lower_scalar_pointer_target(node, &
                                                      context, &
                                                      value_kind, &
                                                      error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_scalar_pointer_target
        module subroutine lower_nullify(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(nullify_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_nullify
        module subroutine lower_pointer_assignment(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(pointer_assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_pointer_assignment
        module subroutine lower_associated(arena, arg_indices, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_associated
    end interface
    interface
        module subroutine lower_inquire(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(inquire_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_inquire
    end interface
    interface
        module subroutine describe_vector_subscript(arena, &
                                                    target, &
                                                    context, &
                                                    base_index, &
                                                    vector_index, &
                                                    literal_index, &
                                                    extent, &
                                                    handled, &
                                                    error_msg, &
                                                    index_offset)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: base_index
            integer, intent(out) :: vector_index
            integer, intent(out) :: literal_index
            integer, intent(out) :: extent
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
            integer(c_int64_t), intent(out), optional :: index_offset
        end subroutine describe_vector_subscript
        module subroutine lower_vector_subscript_assignment(arena, &
                                                            node, &
                                                            target, &
                                                            context, &
                                                            handled, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_vector_subscript_assignment
    end interface
    interface
        module subroutine complex_array_element_addresses(arena, &
                                                          node, &
                                                          context, &
                                                          vk, &
                                                          re_address, &
                                                          im_address, &
                                                          error_msg, &
                                                          feature)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(out) :: re_address, im_address
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: feature
        end subroutine complex_array_element_addresses
        module subroutine complex_array_linear_addresses(context, &
                                                         symbol_index, &
                                                         linear_index, &
                                                         vk, &
                                                         re_addr, &
                                                         im_addr, &
                                                         error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: linear_index
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(out) :: re_addr, im_addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine complex_array_linear_addresses
        logical module function operand_is_whole_complex_array(arena, &
                                                               node_index, &
                                                               context, &
                                                               sym) result(is_arr)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: sym
        end function operand_is_whole_complex_array
        module subroutine load_complex_array_element(arena, &
                                                     node, &
                                                     context, &
                                                     vk, &
                                                     re_val, &
                                                     im_val, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(out) :: re_val, im_val
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_complex_array_element
        module subroutine load_complex_array_linear_element(context, &
                                                            symbol_index, &
                                                            index, &
                                                            vk, &
                                                            re_val, &
                                                            im_val, &
                                                            error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index, index, vk
            type(lr_operand_desc_t), intent(out) :: re_val, im_val
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_complex_array_linear_element
        module subroutine lower_complex_array_element_assignment(arena, &
                                                                 node, &
                                                                 target, &
                                                                 context, &
                                                                 sym_idx, &
                                                                 vk, &
                                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym_idx
            integer, intent(in) :: vk
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_complex_array_element_assignment
        logical module function leaf_folds_whole_complex_array(arena, &
                                                               node_index, &
                                                               context) result(folds)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function leaf_folds_whole_complex_array
        module subroutine store_complex_array_element(context, &
                                                      symbol_index, &
                                                      linear_index, &
                                                      vk, &
                                                      re_val, &
                                                      im_val, &
                                                      error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: linear_index
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(in) :: re_val, im_val
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_complex_array_element
        module subroutine lower_complex_array_constructor(arena, &
                                                          elements, &
                                                          symbol_index, &
                                                          context, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: elements(:)
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_complex_array_constructor
        module subroutine broadcast_complex_scalar_initializer(arena, &
                                                               value_index, &
                                                               symbol_index, &
                                                               array_size, &
                                                               context, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            integer, intent(in) :: symbol_index
            integer, intent(in) :: array_size
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine broadcast_complex_scalar_initializer
        module subroutine lower_complex_array_whole_assignment(arena, &
                                                               node, &
                                                               symbol_index, &
                                                               context, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_complex_array_whole_assignment
    end interface
    interface
        logical module function any_var_name_matches(var_names, name) result(matched)
            character(len=*), intent(in) :: var_names(:)
            character(len=*), intent(in) :: name
        end function any_var_name_matches
        logical module function gather_dummy_names(arena, &
                                                   arg_indices, &
                                                   names, &
                                                   n) result(ok)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: arg_indices(:)
            character(len=64), intent(out) :: names(:)
            integer, intent(in) :: n
        end function gather_dummy_names
        integer module function find_statement_function(context, name) result(index)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function find_statement_function
        logical module function is_declared_in_arena(arena, name) result(declared)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function is_declared_in_arena
        logical module function is_statement_function_definition(arena, &
                                                                 node, &
                                                                 context) result(is_def)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_statement_function_definition
        logical module function is_statement_function_call(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_statement_function_call
        recursive module subroutine lower_statement_function_call(arena, &
                                                                  node_index, &
                                                                  value_kind, &
                                                                  context, &
                                                                  value, &
                                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: value_kind
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_statement_function_call
        module subroutine collect_statement_functions(arena, &
                                                      root_index, &
                                                      context, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_statement_functions
    end interface
    interface
        logical module function format_has_al_descriptor(format_spec)
            character(len=*), intent(in) :: format_spec
        end function format_has_al_descriptor
        module subroutine lower_read_file_al(arena, node, fp, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(read_statement_node), intent(in) :: node
            type(lr_operand_desc_t), intent(in) :: fp
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_read_file_al
    end interface
    interface
        logical module function dummy_is_procedure(arena, &
                                                   body_indices, &
                                                   name) result(is_proc)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: name
        end function dummy_is_procedure
        module subroutine define_procedure_dummy_symbol(context, &
                                                        name, &
                                                        param_index, &
                                                        error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            integer, intent(in) :: param_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_procedure_dummy_symbol
        recursive logical module function body_contains_proc_assignment(arena, &
                                                                        indices, &
                                                                        ptr_name) result(found)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: indices(:)
            character(len=*), intent(in) :: ptr_name
        end function body_contains_proc_assignment
        module subroutine lower_f32_proc_ptr_call(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_proc_ptr_call
        logical module function procedure_actual_name(arena, &
                                                      node_index, &
                                                      context, &
                                                      name) result(is_proc)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: name
        end function procedure_actual_name
        logical module function proc_pointer_f64_target_is_stable(arena, &
                                                                  ptr_name, &
                                                                  context) result(is_stable)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: ptr_name
            type(lowering_context_t), intent(in) :: context
        end function proc_pointer_f64_target_is_stable
        module subroutine emit_intrinsic_procedure_thunks(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_intrinsic_procedure_thunks
        module subroutine procedure_actual_operand(arena, &
                                                   context, &
                                                   name, &
                                                   operand, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            type(lr_operand_desc_t), intent(out) :: operand
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine procedure_actual_operand
        module subroutine lower_f64_proc_ptr_call(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_proc_ptr_call
    end interface
    interface
        integer module function dummy_assumed_shape_rank(arena, &
                                                         body_indices, &
                                                         param_name) result(rank)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_assumed_shape_rank
        logical module function dummy_declared_optional(arena, &
                                                        body_indices, &
                                                        param_name) result(is_optional)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_declared_optional
        integer module function call_arg_param_pos(arg_pos, &
                                                   self_position) result(param_pos)
            integer, intent(in) :: arg_pos
            integer, intent(in) :: self_position
        end function call_arg_param_pos
        module subroutine allocatable_array_actual_data_address(arena, &
                                                                node_index, &
                                                                context, &
                                                                address, &
                                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine allocatable_array_actual_data_address
        module subroutine actual_extent_i64(arena, &
                                            node_index, &
                                            context, &
                                            dim, &
                                            extent, &
                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dim
            type(lr_operand_desc_t), intent(out) :: extent
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine actual_extent_i64
        module subroutine runtime_reduction_accumulator_slot(context, &
                                                             value_kind, &
                                                             reduction_name, &
                                                             slot, &
                                                             identity, &
                                                             error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=*), intent(in) :: reduction_name
            type(lr_operand_desc_t), intent(out) :: slot
            type(lr_operand_desc_t), intent(out) :: identity
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine runtime_reduction_accumulator_slot
        module subroutine runtime_reduction_accumulate(context, &
                                                       value_kind, &
                                                       reduction_name, &
                                                       slot, &
                                                       element, &
                                                       error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=*), intent(in) :: reduction_name
            type(lr_operand_desc_t), intent(in) :: slot
            type(lr_operand_desc_t), intent(in) :: element
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine runtime_reduction_accumulate
        module subroutine runtime_sum_result(context, &
                                             value_kind, &
                                             reduction_name, &
                                             slot, &
                                             value, &
                                             error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=*), intent(in) :: reduction_name
            type(lr_operand_desc_t), intent(in) :: slot
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine runtime_sum_result
        logical module function callee_dummy_assumed_shape_optional(arena, &
                                                                    callee_name, &
                                                                    param_pos) result(is_optional)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_assumed_shape_optional
        logical module function dummy_is_assumed_shape_rank1(arena, &
                                                             body_indices, &
                                                             param_name) result(is_match)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
        end function dummy_is_assumed_shape_rank1
        integer module function callee_dummy_assumed_shape_dims(arena, &
                                                                callee_name, &
                                                                param_pos) result(rank)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_assumed_shape_dims
        module subroutine callee_dummy_assumed_shape_lowers(arena, &
                                                            callee_name, &
                                                            param_pos, &
                                                            context, &
                                                            dim_count, &
                                                            lowers, &
                                                            found, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: dim_count
            integer, intent(out) :: lowers(:)
            logical, intent(out) :: found
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine callee_dummy_assumed_shape_lowers
        module subroutine lower_runtime_reduction(context, &
                                                  source_index, &
                                                  reduction_name, &
                                                  value, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: source_index
            character(len=*), intent(in) :: reduction_name
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_reduction
        logical module function callee_dummy_assumed_shape_rank1(arena, &
                                                                 callee_name, &
                                                                 param_pos) result(is_match)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_assumed_shape_rank1
    end interface
    interface
        logical module function is_file_unit_read(node, context)
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
        end function is_file_unit_read
        module function file_unit_pseudo_name(unit_number) result(name)
            integer, intent(in) :: unit_number
            character(len=24) :: name
        end function file_unit_pseudo_name
        module subroutine reload_i32_symbol(context, sym, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reload_i32_symbol
        module subroutine assign_i32_to_symbol(context, sym, value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            type(lr_operand_desc_t), intent(in) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine assign_i32_to_symbol
        module subroutine set_read_slot(context, sym, slot)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            type(lr_operand_desc_t), intent(in) :: slot
        end subroutine set_read_slot
        module subroutine lower_rewind(node, context, error_msg)
            type(rewind_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_rewind
        module subroutine io_control_value(control_list, keyword, value)
            character(len=*), intent(in) :: control_list
            character(len=*), intent(in) :: keyword
            character(len=:), allocatable, intent(out) :: value
        end subroutine io_control_value
        module subroutine file_read_slot_for_kind(context, &
                                                  sym, &
                                                  scanf_fmt, &
                                                  slot, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            character(len=:), allocatable, intent(out) :: scanf_fmt
            type(lr_operand_desc_t), intent(out) :: slot
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine file_read_slot_for_kind
        module subroutine emit_logical_token_buffer(context, buf, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: buf
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_logical_token_buffer
        module subroutine assign_logical_from_token(context, buf, sym, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: buf
            integer, intent(in) :: sym
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine assign_logical_from_token
        module subroutine branch_on_eof_to_end_label(node, fp, context, error_msg)
            type(read_statement_node), intent(in) :: node
            type(lr_operand_desc_t), intent(in) :: fp
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine branch_on_eof_to_end_label
        module subroutine store_read_iostat_success(node, context, error_msg)
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_read_iostat_success
        module subroutine read_iostat_symbol(node, context, sym, error_msg)
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: sym
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine read_iostat_symbol
        module subroutine store_read_iostat_from_eof(node, &
                                                     fp, &
                                                     context, &
                                                     error_msg, &
                                                     ok_value)
            type(read_statement_node), intent(in) :: node
            type(lr_operand_desc_t), intent(in) :: fp
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            type(lr_operand_desc_t), intent(in), optional :: ok_value
        end subroutine store_read_iostat_from_eof
        module subroutine lower_read_file(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_read_file
    end interface
    interface
        logical module function is_equivalence_operator(op) result(is_eq)
            character(len=*), intent(in) :: op
        end function is_equivalence_operator
        logical module function is_unhandled_call_operand(arena, idx) result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_unhandled_call_operand
        logical module function mask_side_is(side, vk) result(match)
            type(reduction_operand_t), intent(in) :: side
            integer, intent(in) :: vk
        end function mask_side_is
        logical module function mask_side_is_mode4(side, vk) result(match)
            type(reduction_operand_t), intent(in) :: side
            integer, intent(in) :: vk
        end function mask_side_is_mode4
        logical module function mask_side_unsupported_kind(side) result(bad)
            type(reduction_operand_t), intent(in) :: side
        end function mask_side_unsupported_kind
        integer module function context_complex_compare_kind(context, &
                                                             lsym, &
                                                             rsym) result(vk)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: lsym, rsym
        end function context_complex_compare_kind
        integer module function array_symbol_extent(context, sym) result(extent)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: sym
        end function array_symbol_extent
        logical module function supported_reduction_kind(vk) result(ok)
            integer, intent(in) :: vk
        end function supported_reduction_kind
        logical module function array_kind_is(context, sym, vk) result(match)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: sym, vk
        end function array_kind_is
        module subroutine coerce_reduction_operand(context, &
                                                   raw, &
                                                   native_vk, &
                                                   compare_vk, &
                                                   value, &
                                                   error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: raw
            integer, intent(in) :: native_vk, compare_vk
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine coerce_reduction_operand
        module subroutine reduction_side_element(arena, &
                                                 context, &
                                                 sym, &
                                                 flat, &
                                                 scalar_idx, &
                                                 i, &
                                                 compare_vk, &
                                                 value, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym, scalar_idx, i, compare_vk
            integer, allocatable, intent(in) :: flat(:)
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reduction_side_element
        module subroutine try_general_mask_reduction(arena, &
                                                     node, &
                                                     context, &
                                                     accumulate, &
                                                     handled, &
                                                     value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: accumulate
            logical, intent(out) :: handled
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_general_mask_reduction
        module subroutine try_array_mask_reduction(arena, &
                                                   node, &
                                                   context, &
                                                   is_all, &
                                                   handled, &
                                                   value, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: is_all
            logical, intent(out) :: handled
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_array_mask_reduction
    end interface
    interface
        logical module function saved_local_has_data_values(arena, &
                                                            node_index, &
                                                            name, &
                                                            context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: name
            type(lowering_context_t), intent(in) :: context
        end function saved_local_has_data_values
        module subroutine fold_saved_scalar_data(arena, &
                                                 node_index, &
                                                 name, &
                                                 context, &
                                                 value_kind, &
                                                 init_i32, &
                                                 init_f32, &
                                                 init_f64, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: name
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: value_kind
            integer(c_int32_t), intent(inout) :: init_i32
            real(c_float), intent(inout) :: init_f32
            real(c_double), intent(inout) :: init_f64
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_saved_scalar_data
        module subroutine emit_saved_array_globals(arena, &
                                                   node, &
                                                   node_index, &
                                                   context, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(declaration_node), intent(in) :: node
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_saved_array_globals
        module subroutine lower_saved_array_declaration(arena, &
                                                        node, &
                                                        node_index, &
                                                        context, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(declaration_node), intent(in) :: node
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_saved_array_declaration
    end interface
    interface
        logical module function is_equivalence_text(text)
            character(len=*), intent(in) :: text
        end function is_equivalence_text
        module subroutine parse_equivalence_group(text, group, error_msg)
            character(len=*), intent(in) :: text
            character(len=:), allocatable, intent(out) :: group
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine parse_equivalence_group
        integer module function equivalence_kind_size(value_kind) result(sz)
            integer, intent(in) :: value_kind
        end function equivalence_kind_size
        integer module function equivalence_member_size(member) result(sz)
            type(equiv_member_t), intent(in) :: member
        end function equivalence_member_size
        module subroutine emit_equivalence_globals(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_equivalence_globals
        module subroutine bind_equivalence_symbols(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_equivalence_symbols
    end interface
    interface
        recursive logical module function derived_type_extends(context, &
                                                               type_index, &
                                                               ancestor_index) result(yes)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: ancestor_index
        end function derived_type_extends
        module subroutine class_dummy_declared_type_index(context, &
                                                          arena, &
                                                          callee_name, &
                                                          param_pos, &
                                                          type_index)
            type(lowering_context_t), intent(in) :: context
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            integer, intent(out) :: type_index
        end subroutine class_dummy_declared_type_index
        module subroutine class_actual_dynamic_type(context, &
                                                    symbol_index, &
                                                    dynamic_id, &
                                                    error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: dynamic_id
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine class_actual_dynamic_type
        module subroutine emit_class_scalar_descriptor(context, &
                                                       data_address, &
                                                       declared_type_index, &
                                                       dynamic_id, &
                                                       descriptor, &
                                                       error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: data_address
            integer, intent(in) :: declared_type_index
            type(lr_operand_desc_t), intent(in) :: dynamic_id
            type(lr_operand_desc_t), intent(out) :: descriptor
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_class_scalar_descriptor
        module subroutine select_type_component_selector(arena, &
                                                         selector_index, &
                                                         context, &
                                                         sel_index, &
                                                         handled, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: selector_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: sel_index
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine select_type_component_selector
        module subroutine bind_class_dummy_descriptor(context, &
                                                      symbol_index, &
                                                      declared_index, &
                                                      error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: declared_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_class_dummy_descriptor
        module subroutine bind_class_allocatable_descriptor(context, &
                                                            symbol_index, &
                                                            declared_index, &
                                                            error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: declared_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_class_allocatable_descriptor
        module subroutine record_class_allocation(context, &
                                                  symbol_index, &
                                                  data_ptr, &
                                                  dynamic_id, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: data_ptr
            type(lr_operand_desc_t), intent(in) :: dynamic_id
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine record_class_allocation
        module subroutine release_class_allocation(context, symbol_index, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine release_class_allocation
        module subroutine dynamic_type_size_bytes(context, &
                                                  symbol_index, &
                                                  dynamic_id, &
                                                  static_type_index, &
                                                  size_bytes, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: dynamic_id
            integer, intent(in) :: static_type_index
            type(lr_operand_desc_t), intent(out) :: size_bytes
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine dynamic_type_size_bytes
        integer module function type_binding_slot(context, &
                                                  type_index, &
                                                  method_name) result(slot)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            character(len=*), intent(in) :: method_name
        end function type_binding_slot
        logical module function class_receiver_dispatches_dynamically(context, &
                                                                      symbol_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
        end function class_receiver_dispatches_dynamically
        module subroutine class_dispatch_callee(context, &
                                                symbol_index, &
                                                slot, &
                                                callee_ptr, &
                                                error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: slot
            type(lr_operand_desc_t), intent(out) :: callee_ptr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine class_dispatch_callee
        logical module function select_type_selector_is_runtime_polymorphic(context, &
                                                                            sel_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: sel_index
        end function select_type_selector_is_runtime_polymorphic
        integer module function derived_type_depth(context, type_index) result(depth)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
        end function derived_type_depth
        logical module function derived_type_has_extension(context, &
                                                           base_index) result(ext)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: base_index
        end function derived_type_has_extension
        logical module function select_type_selector_is_monomorphic(context, sel_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: sel_index
        end function select_type_selector_is_monomorphic
        module subroutine build_class_scalar_descriptor(context, &
                                                        symbol_index, &
                                                        declared_type_index, &
                                                        descriptor, &
                                                        error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: declared_type_index
            type(lr_operand_desc_t), intent(out) :: descriptor
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine build_class_scalar_descriptor
        module subroutine emit_type_vtables(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_type_vtables
        module subroutine lower_derived_allocate_source(arena, &
                                                        node, &
                                                        target_sym, &
                                                        context, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            integer, intent(in) :: target_sym
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_allocate_source
        module subroutine reject_unsupported_runtime_binding(context, &
                                                             type_index, &
                                                             slot, &
                                                             error_msg)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: slot
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reject_unsupported_runtime_binding
        logical module function select_type_discriminates_subtypes(arena, &
                                                                   guard_indices, &
                                                                   context, &
                                                                   declared_type, &
                                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: guard_indices(:)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: declared_type
            character(len=:), allocatable, intent(out) :: error_msg
        end function select_type_discriminates_subtypes
        module subroutine class_receiver_argument(context, &
                                                  arena, &
                                                  impl_name, &
                                                  position, &
                                                  symbol_index, &
                                                  argument, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: impl_name
            integer, intent(in) :: position
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: argument
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine class_receiver_argument
        module subroutine lower_select_type_derived(arena, &
                                                    node_index, &
                                                    sel_index, &
                                                    sel_name, &
                                                    assoc_name, &
                                                    context, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: sel_index
            character(len=*), intent(in) :: sel_name, assoc_name
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_select_type_derived
        module subroutine lower_select_type_runtime(arena, &
                                                    node_index, &
                                                    sel_index, &
                                                    assoc_name, &
                                                    context, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: sel_index
            character(len=*), intent(in) :: assoc_name
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_select_type_runtime
    end interface
    interface
        module subroutine expand_subroutine_entries(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine expand_subroutine_entries
    end interface
    interface
        integer module function common_kind_bytes(value_kind) result(sz)
            integer, intent(in) :: value_kind
        end function common_kind_bytes
        logical module function is_block_data_member(arena, idx)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_block_data_member
        logical module function index_in_int_list(list, target) result(found)
            integer, intent(in) :: list(:)
            integer, intent(in) :: target
        end function index_in_int_list
        logical module function declaration_names_var(decl, var_name)
            type(declaration_node), intent(in) :: decl
            character(len=*), intent(in) :: var_name
        end function declaration_names_var
        integer module function find_common_slot(slots, slot_count, var_name) result(s)
            type(common_slot_t), intent(in) :: slots(:)
            integer, intent(in) :: slot_count
            character(len=*), intent(in) :: var_name
        end function find_common_slot
        integer module function count_commas(text) result(c)
            character(len=*), intent(in) :: text
        end function count_commas
        integer module function common_slot_bytes(slot) result(sz)
            type(common_slot_t), intent(in) :: slot
        end function common_slot_bytes
        module subroutine split_csv(text, items, count)
            character(len=*), intent(in) :: text
            character(len=:), allocatable, intent(out) :: items(:)
            integer, intent(out) :: count
        end subroutine split_csv
        module subroutine program_declaration_kind_full(arena, &
                                                        var_name, &
                                                        value_kind, &
                                                        is_array, &
                                                        array_size, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: var_name
            integer, intent(out) :: value_kind
            logical, intent(out) :: is_array
            integer, intent(out) :: array_size
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine program_declaration_kind_full
        module subroutine bind_common_block_symbols(arena, &
                                                    node, &
                                                    node_index, &
                                                    context, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(common_block_node), intent(in) :: node
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_common_block_symbols
        module subroutine emit_common_block_globals(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_common_block_globals
    end interface
    interface
        module function saved_local_global_name(node_index, name) result(gname)
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: name
            character(len=:), allocatable :: gname
        end function saved_local_global_name
        module subroutine lower_saved_scalar_declaration(node, &
                                                         node_index, &
                                                         context, &
                                                         value_kind, &
                                                         error_msg)
            type(declaration_node), intent(in) :: node
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_saved_scalar_declaration
        module subroutine emit_saved_local_globals(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_saved_local_globals
    end interface
    interface
        module subroutine lower_compound_internal_write(arena, &
                                                        node, &
                                                        context, &
                                                        format_body, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: format_body
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_compound_internal_write
    end interface
    interface
        recursive logical module function is_character_array_constructor_expression(arena, &
                                                                                    node_index, &
                                                                                    context) result(is_array)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_character_array_constructor_expression
        logical module function character_array_is_dummy(context, node) result(is_dummy)
            type(lowering_context_t), intent(in) :: context
            type(declaration_node), intent(in) :: node
        end function character_array_is_dummy
        module subroutine character_array_element_address(context, &
                                                          symbol_index, &
                                                          linear_index, &
                                                          address, &
                                                          error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine character_array_element_address
        module subroutine lower_allocate_deferred_char_array(arena, &
                                                             node, &
                                                             context, &
                                                             handled, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocate_deferred_char_array
        recursive integer module function character_array_constructor_size(arena, &
                                                                           node_index, &
                                                                           context) result(count)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function character_array_constructor_size
        module subroutine store_character_array_initials(context, &
                                                         symbol_index, &
                                                         character_length, &
                                                         array_size, &
                                                         initial_texts, &
                                                         error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: character_length
            integer, intent(in) :: array_size
            character(len=*), intent(in) :: initial_texts(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_character_array_initials
        module subroutine lower_character_array_element_slot(arena, &
                                                             node, &
                                                             context, &
                                                             symbol_index, &
                                                             slot_addr, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: slot_addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_array_element_slot
        module subroutine emit_character_array_print_items(context, &
                                                           symbol_index, &
                                                           suppress_leading_space, &
                                                           handled, &
                                                           error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            logical, intent(in) :: suppress_leading_space
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_character_array_print_items
        module subroutine lower_character_array_whole_assignment(arena, &
                                                                 node, &
                                                                 symbol_index, &
                                                                 context, &
                                                                 handled, &
                                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_array_whole_assignment
        recursive module subroutine character_array_constructor_element_operands(arena, &
                                                                                 node_index, &
                                                                                 element_index, &
                                                                                 context, &
                                                                                 data_ptr, &
                                                                                 length, &
                                                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index, element_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: data_ptr, length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine character_array_constructor_element_operands
        module subroutine lower_character_array_element_assignment(arena, &
                                                                   node, &
                                                                   target, &
                                                                   context, &
                                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_array_element_assignment
        module subroutine lower_character_array_element_print(arena, &
                                                              node, &
                                                              context, &
                                                              use_value, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: use_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_array_element_print
        module subroutine lower_character_array_declaration(node, context, error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_array_declaration
    end interface
    interface
        recursive module function expression_value_kind(arena, node_index, context, default_kind) result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: default_kind
            integer :: value_kind
            integer :: symbol_index
            integer :: call_arg_count
            integer :: call_arg_kinds(MAX_PROC_ARGS)
            integer :: call_arg_ranks(MAX_PROC_ARGS)
            integer :: external_index
            character(len=:), allocatable :: id_name, id_err, callee_name
        end function expression_value_kind
        pure module function allocatable_elem_size(value_kind) result(sz)
            integer, intent(in) :: value_kind
            integer(c_int64_t) :: sz
        end function allocatable_elem_size
        recursive module subroutine call_argument_kinds(arena, node, context, &
                         default_kind, arg_count, arg_kinds)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: default_kind
            integer, intent(out) :: arg_count
            integer, intent(out) :: arg_kinds(MAX_PROC_ARGS)
        end subroutine call_argument_kinds
        module function absent_optional_operand(context) result(operand)
            type(lowering_context_t), intent(in) :: context
            type(lr_operand_desc_t) :: operand
        end function absent_optional_operand
        module subroutine store_reference_value(context, symbol_index, value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_reference_value
        module subroutine prepare_reference_args(arena, &
                                                 actual_indices, &
                                                 context, &
                                                 default_kind, &
                                                 callee_name, &
                                                 args, &
                                                 copyback_indices, &
                                                 error_msg, &
                                                 self_position)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: actual_indices(:)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: default_kind
            character(len=*), intent(in) :: callee_name
            type(lr_operand_desc_t), allocatable, intent(out) :: args(:)
            integer, allocatable, intent(out) :: copyback_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: self_position
        end subroutine prepare_reference_args
        logical module function external_dummy_is_class(context, callee_name, param_pos)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function external_dummy_is_class
        logical module function external_dummy_is_opaque(context, callee_name, param_pos)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function external_dummy_is_opaque
        logical module function actual_is_allocatable_component(arena, &
                                                                node_index, &
                                                                context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_allocatable_component
        logical module function actual_is_rank2_allocatable_component(arena, &
                                                                      node_index, &
                                                                      context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_rank2_allocatable_component
        recursive logical module function actual_is_array_expression(arena, &
                                                                     node_index, &
                                                                     context) result(is_array)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_array_expression
        module subroutine array_expression_actual_address(arena, &
                                                          node_index, &
                                                          context, &
                                                          callee_name, &
                                                          param_pos, &
                                                          default_kind, &
                                                          address, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            integer, intent(in) :: default_kind
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine array_expression_actual_address
        logical module function registered_procedure_body_missing(arena, &
                                                                  context, &
                                                                  name) result(missing)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function registered_procedure_body_missing
        logical module function enclosing_dummy_argument_name(arena, &
                                                              context, &
                                                              name) result(is_dummy)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function enclosing_dummy_argument_name
        logical module function callee_dummy_is_alternate_return(arena, &
                                                                 callee_name, &
                                                                 param_pos) result(is_altret)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_alternate_return
        logical module function procedure_node_is_interface_signature(arena, &
                                                                      node_index) result(is_signature)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function procedure_node_is_interface_signature
        logical module function procedure_body_node_present(arena, &
                                                            context, &
                                                            name) result(present)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function procedure_body_node_present
        logical module function call_has_array_dummy(arena, &
                                                     callee_name, &
                                                     arg_indices, &
                                                     sp) result(has_array)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: arg_indices(:)
            integer, intent(in) :: sp
        end function call_has_array_dummy
        logical module function callee_dummy_is_inferred(arena, &
                                                         callee_name, &
                                                         param_pos) result(is_inferred)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_inferred
        integer module function actual_argument_value_kind(arena, &
                                                           node_index, &
                                                           context, &
                                                           dummy_kind) result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: dummy_kind
        end function actual_argument_value_kind
        integer module function scalar_value_class(value_kind) result(value_class)
            integer, intent(in) :: value_kind
        end function scalar_value_class
        module subroutine dummy_explicit_element_count(arena, &
                                                       context, &
                                                       body_indices, &
                                                       param_name, &
                                                       element_count, &
                                                       known, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, allocatable, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: param_name
            integer(c_int64_t), intent(out) :: element_count
            logical, intent(out) :: known
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine dummy_explicit_element_count
        module subroutine section_available_element_count(arena, &
                                                          node, &
                                                          context, &
                                                          element_count, &
                                                          known, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_slice_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: element_count
            logical, intent(out) :: known
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine section_available_element_count
        logical module function call_is_reshape(node)
            type(call_or_subscript_node), intent(in) :: node
        end function call_is_reshape
        logical module function actual_is_derived(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_derived
        logical module function actual_is_pointer(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_pointer
        logical module function actual_is_whole_array(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_whole_array
        logical module function is_vector_subscript_actual(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_vector_subscript_actual
        module subroutine try_lower_elemental_subroutine_array_call(arena, &
                                                                    callee_name, &
                                                                    arg_indices, &
                                                                    context, &
                                                                    handled, &
                                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: callee_name
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_lower_elemental_subroutine_array_call
        logical module function any_vector_subscript_actual(arena, arg_indices, context)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(in) :: context
        end function any_vector_subscript_actual
        logical module function actual_is_definite_scalar(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_definite_scalar
        module subroutine derived_actual_address(arena, &
                                                 node_index, &
                                                 context, &
                                                 address, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine derived_actual_address
        module subroutine whole_array_actual_address(arena, &
                                                     node_index, &
                                                     context, &
                                                     address, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine whole_array_actual_address
        logical module function actual_is_contiguous_section(arena, &
                                                             node_index, &
                                                             context, &
                                                             allow_derived)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical, intent(in), optional :: allow_derived
        end function actual_is_contiguous_section
        module subroutine section_actual_address(arena, &
                                                 node_index, &
                                                 context, &
                                                 address, &
                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine section_actual_address
        logical module function actual_is_allocatable_array(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_allocatable_array
        logical module function name_is_generic_specific(context, &
                                                         name) result(is_specific)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function name_is_generic_specific
        integer module function arg_default_kind(arena, &
                                                 context, &
                                                 callee_name, &
                                                 param_pos, &
                                                 fallback_kind) result(kind)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            integer, intent(in) :: fallback_kind
        end function arg_default_kind
        integer module function external_dummy_value_kind(context, &
                                                          callee_name, &
                                                          param_pos) result(value_kind)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function external_dummy_value_kind
        module subroutine prepare_reference_arg(arena, &
                                                node_index, &
                                                context, &
                                                default_kind, &
                                                arg, &
                                                copyback_index, &
                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: default_kind
            type(lr_operand_desc_t), intent(out) :: arg
            integer, intent(out) :: copyback_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine prepare_reference_arg
        module subroutine call_argument_ranks(arena, node, context, arg_count, arg_ranks)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: arg_count
            integer, intent(out) :: arg_ranks(MAX_PROC_ARGS)
        end subroutine call_argument_ranks
        integer module function expression_value_rank(arena, &
                                                      node_index, &
                                                      context) result(rank)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function expression_value_rank
        module subroutine lower_expression_by_kind(arena, &
                                                   node_index, &
                                                   context, &
                                                   value_kind, &
                                                   value, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_expression_by_kind
        module subroutine make_reference_argument(context, &
                                                  value_kind, &
                                                  value, &
                                                  address, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            type(lr_operand_desc_t), intent(in) :: value
            type(lr_operand_desc_t), intent(out) :: address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine make_reference_argument
        module subroutine copy_back_reference_args(context, &
                                                   args, &
                                                   copyback_indices, &
                                                   error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: args(:)
            integer, intent(in) :: copyback_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine copy_back_reference_args
        integer module function expression_array_access_rank(arena, &
                                                             node, &
                                                             node_index, &
                                                             context) result(rank)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function expression_array_access_rank
        integer module function count_scalar_indices(arena, node) result(count)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
        end function count_scalar_indices
        logical module function is_section_index(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_section_index
        module subroutine check_dummy_intent_definitions(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_dummy_intent_definitions
        logical module function name_is_dummy(arena, param_indices, name) result(is_dummy)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: param_indices(:)
            character(len=*), intent(in) :: name
        end function name_is_dummy
        logical module function declaration_is_intent_in(arena, &
                                                         decl_index, &
                                                         context) result(is_in)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: decl_index
            type(lowering_context_t), intent(in) :: context
        end function declaration_is_intent_in
        logical module function is_keyword_actual(arena, idx, dummy_name, value_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            character(len=:), allocatable, intent(out) :: dummy_name
            integer, intent(out) :: value_index
        end function is_keyword_actual
        integer module function dummy_name_position(dummy_names, &
                                                    count, &
                                                    dummy_name) result(pos)
            character(len=*), intent(in) :: dummy_names(:)
            integer, intent(in) :: count
            character(len=*), intent(in) :: dummy_name
        end function dummy_name_position
        module subroutine resolve_keyword_actuals(arena, &
                                                  context, &
                                                  actual_indices, &
                                                  callee_name, &
                                                  self_position, &
                                                  mapped, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: actual_indices(:)
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: self_position
            integer, allocatable, intent(out) :: mapped(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine resolve_keyword_actuals
        module function intent_text(intent_code) result(text)
            integer, intent(in) :: intent_code
            character(len=:), allocatable :: text
        end function intent_text
        logical module function callee_dummy_is_array_ctx(arena, &
                                                          context, &
                                                          callee_name, &
                                                          param_pos) result(is_array)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
        end function callee_dummy_is_array_ctx
    end interface
    interface
        module subroutine extract_type_spec_len(type_spec, len_expr, error_msg)
            character(len=*), intent(in) :: type_spec
            character(len=:), allocatable, intent(out) :: len_expr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine extract_type_spec_len
        recursive module subroutine array_expression_static_extent(arena, &
                                                                   expr_index, &
                                                                   context, &
                                                                   extent, &
                                                                   known)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: extent
            logical, intent(out) :: known
        end subroutine array_expression_static_extent
        module subroutine record_allocatable_static_size(arena, &
                                                         size_index, &
                                                         symbol_index, &
                                                         context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: size_index
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
        end subroutine record_allocatable_static_size
        module subroutine allocate_target(arena, &
                                          node, &
                                          name, &
                                          size_index1, &
                                          size_index2, &
                                          size_index3, &
                                          size_index4, &
                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            character(len=:), allocatable, intent(out) :: name
            integer, intent(out) :: size_index1, size_index2, size_index3, size_index4
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine allocate_target
        logical module function allocatable_assignment_rhs_is_matmul(arena, &
                                                                     node) result(is_matmul)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
        end function allocatable_assignment_rhs_is_matmul
        logical module function enter_liric_block(context, block_id, error_msg) result(ok)
            type(lowering_context_t), intent(inout) :: context
            integer(c_int32_t), intent(in) :: block_id
            character(len=:), allocatable, intent(out) :: error_msg
        end function enter_liric_block
        module subroutine allocatable_descriptor_extent_i32(context, &
                                                            symbol_index, &
                                                            dim, &
                                                            extent_i32, &
                                                            error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index, dim
            type(lr_operand_desc_t), intent(out) :: extent_i32
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine allocatable_descriptor_extent_i32
        recursive integer module function elementwise_expression_extent(arena, &
                                                                        node_index, &
                                                                        context) result(n)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function elementwise_expression_extent
        logical module function is_scalar_broadcast_to_allocatable(arena, &
                                                                   node_index, &
                                                                   context) result(scalar)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_scalar_broadcast_to_allocatable
        module subroutine lower_allocatable_element_value(arena, &
                                                          expr_index, &
                                                          vk, &
                                                          context, &
                                                          value, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            integer, intent(in) :: vk
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_element_value
        logical module function emit_allocatable_element_store(context, &
                                                               vk, &
                                                               value, &
                                                               addr, &
                                                               error_msg) result(ok)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(in) :: value, addr
            character(len=:), allocatable, intent(out) :: error_msg
        end function emit_allocatable_element_store
        logical module function emit_allocatable_element_load(context, &
                                                              vk, &
                                                              addr, &
                                                              value, &
                                                              error_msg) result(ok)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(in) :: addr
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end function emit_allocatable_element_load
        module subroutine lower_move_alloc(arena, arg_indices, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_move_alloc
        logical module function is_allocatable_element_ref(node, context) result(is_ref)
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_allocatable_element_ref
        logical module function is_declared_array_element_ref(node, &
                                                              context) result(is_ref)
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_declared_array_element_ref
        module subroutine lower_allocatable_element_address(arena, &
                                                            node, &
                                                            symbol_index, &
                                                            context, &
                                                            element_address, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: element_address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_element_address
        module subroutine emit_allocatable_character_print_items(context, &
                                                                 sym, &
                                                                 handled, &
                                                                 error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_allocatable_character_print_items
        module subroutine declare_allocatable(context, &
                                              name, &
                                              rank, &
                                              value_kind, &
                                              error_msg, &
                                              element_bytes)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            integer, intent(in) :: rank
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            integer(c_int64_t), intent(in), optional :: element_bytes
        end subroutine declare_allocatable
        module subroutine validate_allocate_status_specifiers(arena, &
                                                              node, &
                                                              context, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine validate_allocate_status_specifiers
        module subroutine lower_allocate_i32_1d(arena, &
                                                size_index, &
                                                symbol_index, &
                                                context, &
                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: size_index
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocate_i32_1d
        module subroutine lower_allocatable_constructor_assignment(arena, &
                                                                   ctor, &
                                                                   symbol_index, &
                                                                   context, &
                                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_literal_node), intent(in) :: ctor
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_constructor_assignment
        module subroutine lower_allocatable_character_array_assignment(arena, &
                                                                       node, &
                                                                       symbol_index, &
                                                                       context, &
                                                                       handled, &
                                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_character_array_assignment
        module subroutine lower_allocatable_scalar_broadcast(arena, &
                                                             value_index, &
                                                             symbol_index, &
                                                             context, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_scalar_broadcast
        module subroutine lower_allocatable_matvec_assignment(a_sym, &
                                                              b_sym, &
                                                              target_sym, &
                                                              context, &
                                                              error_msg)
            integer, intent(in) :: a_sym, b_sym, target_sym
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_matvec_assignment
        module subroutine init_allocatable_character_blanks(context, &
                                                            symbol_index, &
                                                            error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine init_allocatable_character_blanks
        module subroutine lower_allocatable_character_element_assignment(arena, &
                                                                         node, &
                                                                         target, &
                                                                         context, &
                                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_character_element_assignment
        module subroutine lower_allocatable_character_element_print(arena, &
                                                                    node, &
                                                                    context, &
                                                                    use_value, &
                                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: use_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_character_element_print
        module subroutine lower_allocated(arena, arg_indices, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocated
        module subroutine lower_allocatable_declaration(node, &
                                                        context, &
                                                        error_msg, &
                                                        value_kind_override)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: value_kind_override
        end subroutine lower_allocatable_declaration
        module subroutine lower_allocatable_elementwise_assignment(arena, &
                                                                   node, &
                                                                   symbol_index, &
                                                                   context, &
                                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_elementwise_assignment
        module subroutine lower_allocatable_matmul_assignment(arena, &
                                                              node, &
                                                              target_sym, &
                                                              context, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: target_sym
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_matmul_assignment
        module subroutine lower_deallocate_statement(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(deallocate_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_deallocate_statement
        module subroutine lower_allocatable_runtime_whole_copy(arena, &
                                                               node, &
                                                               target_sym, &
                                                               context, &
                                                               handled, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: target_sym
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocatable_runtime_whole_copy
        module subroutine lower_allocate_statement(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(allocate_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocate_statement
    end interface
    interface
        module subroutine alloc_runtime_extent_i32(context, sym, extent_i32, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            type(lr_operand_desc_t), intent(out) :: extent_i32
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine alloc_runtime_extent_i32
        module subroutine lower_allocate_i32_extents(extents, symbol_index, &
                                                     context, error_msg)
            type(lr_operand_desc_t), intent(in) :: extents(:)
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocate_i32_extents
        module subroutine try_lower_runtime_elemental_assignment(arena, node, &
                target_sym, context, handled, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: target_sym
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_lower_runtime_elemental_assignment
        module subroutine lower_pointer_array_whole_assignment(arena, node, &
                                                               target_sym, &
                                                               context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: target_sym
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_pointer_array_whole_assignment
        module subroutine emit_pointer_section_print_items(arena, node_index, &
                                                           context, handled, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_pointer_section_print_items
        module subroutine array_intrinsic_result_shape(arena, expr_index, &
                                                       context, vk, rank, dims)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: vk, rank
            integer, intent(out) :: dims(ARRAY_MAX_RANK)
        end subroutine array_intrinsic_result_shape
        module subroutine named_target_view(arena, name, location_index, rank, &
                                            context, base, lowers, extents, &
                                            strides, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(in) :: location_index, rank
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: base, lowers(7), extents(7), &
                                                   strides(7)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine named_target_view
        module subroutine emit_array_value_store(context, value_kind, value, addr, &
                                                 error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            type(lr_operand_desc_t), intent(in) :: value
            type(lr_operand_desc_t), intent(in) :: addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_value_store
        logical module function is_general_section(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_general_section
        module subroutine materialize_general_section(arena, node_index, context, &
                                                      symbol_index, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_general_section
        module subroutine check_vector_assignment(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_vector_assignment
        module subroutine lower_general_section_assignment(arena, node, context, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_general_section_assignment
        module subroutine lower_vector_target_assignment(arena, node, target, &
                                                         context, handled, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_vector_target_assignment
        module subroutine materialize_array_value(arena, expr_index, context, &
                                                  symbol_index, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_array_value
        module subroutine materialize_reshape(arena, expr_index, context, &
                                              symbol_index, handled, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: symbol_index
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_reshape
        module subroutine materialize_runtime_elemental(arena, expr_index, &
                                                        context, symbol_index, &
                                                        handled, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: symbol_index
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_runtime_elemental
        module subroutine runtime_elemental_size(arena, expr_index, dim, &
                                                 context, value, handled, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index, dim
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine runtime_elemental_size
        module subroutine create_runtime_array_temp(context, element_kind, rank, &
                                                    extents_i32, symbol_index, &
                                                    error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: element_kind
            integer, intent(in) :: rank
            type(lr_operand_desc_t), intent(in) :: extents_i32(:)
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine create_runtime_array_temp
        module subroutine release_array_temps_since(context, mark, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: mark
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine release_array_temps_since
        module subroutine pointer_section_view(arena, node_index, context, view, &
                                               is_view, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: view
            logical, intent(out) :: is_view
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine pointer_section_view
        module subroutine try_lower_elemental_loop(arena, expr_index, &
                                                   target_sym, context, handled, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            integer, intent(in) :: target_sym
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_lower_elemental_loop
        logical module function bound_cached_element(context, node_index, &
                                                     kind, value, error_msg) &
                result(found)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: node_index
            integer, intent(in) :: kind
            type(lr_operand_desc_t), intent(inout) :: value
            character(len=:), allocatable, intent(inout) :: error_msg
        end function bound_cached_element
        integer module function bound_cached_kind(context, node_index) &
                result(kind)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: node_index
        end function bound_cached_kind
        logical module function is_elemental_intrinsic_name(name) &
                result(elemental)
            character(len=*), intent(in) :: name
        end function is_elemental_intrinsic_name
        module subroutine begin_index_loop(context, count, loop, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: count
            type(index_loop_t), intent(out) :: loop
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine begin_index_loop
        module subroutine end_index_loop(context, loop, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(index_loop_t), intent(in) :: loop
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine end_index_loop
        module subroutine array_element_count_i32(context, sym, count, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            type(lr_operand_desc_t), intent(out) :: count
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine array_element_count_i32
        module subroutine emit_fill_loop(context, target_sym, value, handled, &
                                         error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: target_sym
            type(lr_operand_desc_t), intent(in) :: value
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_fill_loop
        module subroutine alloc_runtime_element_count_i32(context, sym, &
                                                          count_i32, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym
            type(lr_operand_desc_t), intent(out) :: count_i32
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine alloc_runtime_element_count_i32
        module subroutine load_alloc_element_runtime(context, &
                                                     sym, &
                                                     vk, &
                                                     index_i32, &
                                                     value, &
                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym, vk
            type(lr_operand_desc_t), intent(in) :: index_i32
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_alloc_element_runtime
        module subroutine alloc_component_extent_i32(context, &
                                                     desc_addr, &
                                                     extent_i32, &
                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: desc_addr
            type(lr_operand_desc_t), intent(out) :: extent_i32
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine alloc_component_extent_i32
        module subroutine load_alloc_component_element(context, &
                                                       desc_addr, &
                                                       vk, &
                                                       index_i32, &
                                                       value, &
                                                       error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: desc_addr
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(in) :: index_i32
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_alloc_component_element
        integer module function derived_component_access_kind_at(arena, &
                                                                 access_index, &
                                                                 context) result(comp_kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(in) :: context
        end function derived_component_access_kind_at
        logical module function runtime_local_array_kind_ok(value_kind) result(ok)
            integer, intent(in) :: value_kind
        end function runtime_local_array_kind_ok
        integer(c_int64_t) module function runtime_descriptor_dim_offset(dim, &
                                                                         field) result(offset)
            integer, intent(in) :: dim
            integer(c_int64_t), intent(in) :: field
        end function runtime_descriptor_dim_offset
        logical module function symbol_is_runtime_local_array(context, sym) result(is_rt)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: sym
        end function symbol_is_runtime_local_array
        module subroutine emit_array_print_loop(context, sym, vk, extent, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym, vk
            type(lr_operand_desc_t), intent(in) :: extent
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_print_loop
        module subroutine emit_runtime_local_array_print(context, sym, vk, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym, vk
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_runtime_local_array_print
        module subroutine emit_runtime_alloc_print(context, sym, vk, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym, vk
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_runtime_alloc_print
        module subroutine emit_runtime_alloc_component_print(context, &
                                                             desc_addr, &
                                                             vk, &
                                                             error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: desc_addr
            integer, intent(in) :: vk
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_runtime_alloc_component_print
        module subroutine lower_runtime_local_array_assignment(arena, &
                                                               node, &
                                                               dst_sym, &
                                                               context, &
                                                               handled, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: dst_sym
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_local_array_assignment
        module subroutine define_runtime_array_symbol(context, &
                                                      node, &
                                                      name, &
                                                      value_kind, &
                                                      error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(declaration_node), intent(in) :: node
            character(len=*), intent(in) :: name
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_runtime_array_symbol
        module subroutine lower_alloc_component_reduction(arena, &
                                                          access_index, &
                                                          context, &
                                                          reduction_name, &
                                                          value, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: reduction_name
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_alloc_component_reduction
    end interface
    interface
        module subroutine interface_body_procedure_name(arena, node_index, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
        end subroutine interface_body_procedure_name
        integer module function find_function_index(context, name) result(idx)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function find_function_index
        integer module function specific_arg_kind(context, fn_index, arg_pos) result(kind)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: fn_index, arg_pos
        end function specific_arg_kind
        integer module function specific_arg_rank(context, fn_index, arg_pos) result(rank)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: fn_index, arg_pos
        end function specific_arg_rank
        logical module function is_named_operator_token(token)
            character(len=*), intent(in) :: token
        end function is_named_operator_token
        module function operator_specific_name(context, slot) result(name)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: slot
            character(len=:), allocatable :: name
        end function operator_specific_name
        integer module function operator_return_kind(context, slot) result(kind)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: slot
        end function operator_return_kind
        module subroutine grow_generics(context)
            type(lowering_context_t), intent(inout) :: context
        end subroutine grow_generics
        integer module function find_generic(context, name) result(idx)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function find_generic
        logical module function generic_signature_matches(stored_count, &
                                                          stored_kinds, &
                                                          stored_ranks, &
                                                          call_count, &
                                                          call_kinds, &
                                                          call_ranks) result(ok)
            integer, intent(in) :: stored_count
            integer, intent(in) :: stored_kinds(MAX_PROC_ARGS)
            integer, intent(in) :: stored_ranks(MAX_PROC_ARGS)
            integer, intent(in) :: call_count
            integer, intent(in) :: call_kinds(MAX_PROC_ARGS)
            integer, intent(in) :: call_ranks(MAX_PROC_ARGS)
        end function generic_signature_matches
        logical module function has_bind_c(clause)
            character(len=:), allocatable, intent(in) :: clause
        end function has_bind_c
        module subroutine bind_c_name(clause, fortran_name, c_name)
            character(len=*), intent(in) :: clause
            character(len=*), intent(in) :: fortran_name
            character(len=:), allocatable, intent(out) :: c_name
        end subroutine bind_c_name
        logical module function is_c_null_ptr_arg(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_c_null_ptr_arg
        integer module function external_procedure_index(context, name) result(idx)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function external_procedure_index
        module subroutine import_host_module_renames(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine import_host_module_renames
        module subroutine copy_callable_tables(source, destination)
            type(lowering_context_t), intent(in) :: source
            type(lowering_context_t), intent(inout) :: destination
        end subroutine copy_callable_tables
        module subroutine refresh_operator_kinds(context)
            type(lowering_context_t), intent(inout) :: context
        end subroutine refresh_operator_kinds
        module subroutine register_type_bound_operators(context, type_index, &
                                                        error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_type_bound_operators
        integer module function find_operator_slot(context, &
                                                   op_token, &
                                                   is_assignment) result(idx)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: op_token
            logical, intent(in) :: is_assignment
        end function find_operator_slot
        integer module function find_operator(context, &
                                              op_token, &
                                              left_kind, &
                                              right_kind, &
                                              is_assignment, &
                                              left_type, &
                                              right_type) result(specific_slot)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: op_token
            integer, intent(in) :: left_kind, right_kind
            logical, intent(in) :: is_assignment
            integer, intent(in) :: left_type, right_type
        end function find_operator
        recursive integer module function operand_derived_type(arena, &
                                                               node_index, &
                                                               context) &
                result(type_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function operand_derived_type
        integer module function find_unary_operator(context, &
                                                    op_token, &
                                                    operand_kind) result(specific_slot)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: op_token
            integer, intent(in) :: operand_kind
        end function find_unary_operator
        integer module function generic_return_kind(context, &
                                                    generic_idx, &
                                                    call_arg_count, &
                                                    call_arg_kinds, &
                                                    call_arg_ranks) result(ret_kind)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: generic_idx, call_arg_count
            integer, intent(in) :: call_arg_kinds(MAX_PROC_ARGS)
            integer, intent(in) :: call_arg_ranks(MAX_PROC_ARGS)
        end function generic_return_kind
        module subroutine add_external_procedure(context, &
                                                 fortran_name, &
                                                 c_name, &
                                                 return_kind, &
                                                 arg_count, &
                                                 by_reference, &
                                                 arg_kinds, &
                                                 arg_names, &
                                                 arg_optionals, &
                                                 arg_values, &
                                                 arg_intents, &
                                                 arg_ranks, &
                                                 arg_extents, &
                                                 is_bind_c, &
                                                 arg_opaque, &
                                                 arg_class, &
                                                 arg_class_types, &
                                                 arg_class_type_identities, &
                                                 require_class_type_identities)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: fortran_name, c_name
            integer, intent(in) :: return_kind, arg_count
            logical, intent(in), optional :: by_reference
            integer, intent(in), optional :: arg_kinds(:)
            character(len=*), intent(in), optional :: arg_names(:)
            logical, intent(in), optional :: arg_optionals(:)
            logical, intent(in), optional :: arg_values(:)
            integer, intent(in), optional :: arg_intents(:)
            integer, intent(in), optional :: arg_ranks(:)
            integer, intent(in), optional :: arg_extents(:)
            logical, intent(in), optional :: is_bind_c
            logical, intent(in), optional :: arg_opaque(:)
            logical, intent(in), optional :: arg_class(:)
            character(len=*), intent(in), optional :: arg_class_types(:)
            character(len=*), intent(in), optional :: arg_class_type_identities(:)
            logical, intent(in), optional :: require_class_type_identities
        end subroutine add_external_procedure
        module subroutine lower_module_proc_i32_call(arena, &
                                                     node, &
                                                     ext_idx, &
                                                     context, &
                                                     value, &
                                                     error_msg, &
                                                     callee_name, &
                                                     argument_kind)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: callee_name
            integer, intent(in), optional :: argument_kind
        end subroutine lower_module_proc_i32_call
        module subroutine lower_module_proc_f32_call(arena, &
                                                     node, &
                                                     ext_idx, &
                                                     context, &
                                                     value, &
                                                     error_msg, &
                                                     callee_name)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: callee_name
        end subroutine lower_module_proc_f32_call
        module subroutine lower_module_proc_f64_call(arena, &
                                                     node, &
                                                     ext_idx, &
                                                     context, &
                                                     value, &
                                                     error_msg, &
                                                     callee_name)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: callee_name
        end subroutine lower_module_proc_f64_call
        module subroutine lower_module_proc_void_call(arena, &
                                                      node_index, &
                                                      ext_idx, &
                                                      context, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_module_proc_void_call
        module subroutine prepare_bind_c_args(arena, &
                                              actual_indices, &
                                              ext_idx, &
                                              context, &
                                              args, &
                                              copyback_indices, &
                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: actual_indices(:)
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), allocatable, intent(out) :: args(:)
            integer, allocatable, intent(out) :: copyback_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine prepare_bind_c_args
        module subroutine register_operator_interface(arena, &
                                                      node, &
                                                      context, &
                                                      is_assignment, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(interface_block_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: is_assignment
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_operator_interface
        module subroutine lower_external_i32_call(arena, &
                                                  node, &
                                                  ext_idx, &
                                                  context, &
                                                  value, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_external_i32_call
        module subroutine lower_external_void_call(arena, &
                                                   node_index, &
                                                   ext_idx, &
                                                   context, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_external_void_call
        module subroutine lower_external_complex_call(arena, &
                                                      node, &
                                                      ext_idx, &
                                                      context, &
                                                      is_double, &
                                                      re_value, &
                                                      im_value, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: ext_idx
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: is_double
            type(lr_operand_desc_t), intent(out) :: re_value, im_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_external_complex_call
        module function degeneric_call_name(context, &
                                            name, &
                                            call_arg_count, &
                                            call_arg_kinds, &
                                            call_arg_ranks) result(resolved)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer, intent(in) :: call_arg_count
            integer, intent(in) :: call_arg_kinds(MAX_PROC_ARGS)
            integer, intent(in) :: call_arg_ranks(MAX_PROC_ARGS)
            character(len=:), allocatable :: resolved, dealiased
        end function degeneric_call_name
        integer module function generic_call_return_kind(context, &
                                                         name, &
                                                         call_arg_count, &
                                                         call_arg_kinds, &
                                                         call_arg_ranks) result(ret_kind)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer, intent(in) :: call_arg_count
            integer, intent(in) :: call_arg_kinds(MAX_PROC_ARGS)
            integer, intent(in) :: call_arg_ranks(MAX_PROC_ARGS)
        end function generic_call_return_kind
        module subroutine register_generic_interface(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(interface_block_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_generic_interface
        module subroutine lower_interface_block(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(interface_block_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_interface_block
    end interface
    interface
        logical module function module_declaration_is_array(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function module_declaration_is_array
        logical module function module_declaration_is_allocatable(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function module_declaration_is_allocatable
        module subroutine module_allocatable_array_info(arena, &
                                                        var_idx, &
                                                        value_kind, &
                                                        rank, &
                                                        context, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            integer, intent(out) :: value_kind
            integer, intent(out) :: rank
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine module_allocatable_array_info
        logical module function module_declaration_is_multi(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function module_declaration_is_multi
        module subroutine module_declaration_var_names(arena, node_index, names)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=64), allocatable, intent(out) :: names(:)
        end subroutine module_declaration_var_names
        logical module function module_declaration_has_initializer(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function module_declaration_has_initializer
        integer module function module_var_derived_type_index(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function module_var_derived_type_index
        module subroutine fold_module_derived_constructor_slots(arena, &
                                                                var_idx, &
                                                                di, &
                                                                context, &
                                                                init_slots, &
                                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            integer, intent(in) :: di
            type(lowering_context_t), intent(in) :: context
            integer(c_int32_t), intent(inout) :: init_slots(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_module_derived_constructor_slots
        integer(c_int32_t) module function logical_literal_to_i32(lit_value) result(v)
            character(len=*), intent(in) :: lit_value
        end function logical_literal_to_i32
        module subroutine bind_module_constants_in_context(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_module_constants_in_context
        module subroutine module_array_variable_info(arena, &
                                                     var_idx, &
                                                     context, &
                                                     value_kind, &
                                                     array_size, &
                                                     array_lower, &
                                                     error_msg, &
                                                     array_rank, &
                                                     array_dim_sizes, &
                                                     array_dim_lowers)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: value_kind
            integer, intent(out) :: array_size
            integer, intent(out) :: array_lower
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(out), optional :: array_rank
            integer, intent(out), optional :: array_dim_sizes(:)
            integer, intent(out), optional :: array_dim_lowers(:)
        end subroutine module_array_variable_info
        module subroutine fold_module_array_initializer(arena, &
                                                        var_idx, &
                                                        value_kind, &
                                                        array_size, &
                                                        context, &
                                                        array_i32, &
                                                        array_f32, &
                                                        array_f64, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            integer, intent(in) :: value_kind
            integer, intent(in) :: array_size
            type(lowering_context_t), intent(in) :: context
            integer(c_int32_t), intent(inout), allocatable :: array_i32(:)
            real(c_float), intent(inout), allocatable :: array_f32(:)
            real(c_double), intent(inout), allocatable :: array_f64(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_module_array_initializer
        module subroutine bind_one_derived_module_variable(arena, &
                                                           var_idx, &
                                                           sym_name, &
                                                           global_id, &
                                                           context, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            character(len=*), intent(in) :: sym_name
            integer(c_int32_t), intent(in) :: global_id
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_one_derived_module_variable
        module subroutine module_variable_kind(arena, &
                                               var_idx, &
                                               value_kind, &
                                               status, &
                                               context, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            integer, intent(out) :: value_kind
            integer, intent(out) :: status
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine module_variable_kind
        module subroutine probe_module_array_initializer(arena, &
                                                         var_idx, &
                                                         value_kind, &
                                                         array_size, &
                                                         context, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx, value_kind, array_size
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine probe_module_array_initializer
        module subroutine bind_one_module_variable(arena, &
                                                   var_idx, &
                                                   value_kind, &
                                                   var_name, &
                                                   module_name, &
                                                   context, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: var_idx
            integer, intent(in) :: value_kind
            character(len=*), intent(in) :: var_name
            character(len=*), intent(in) :: module_name
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_one_module_variable
        module subroutine lower_module_variables(arena, root_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_module_variables
        module subroutine bind_module_variables_in_context(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_module_variables_in_context
    end interface
    interface
        module subroutine describe_array_section(arena, &
                                                 slice_node, &
                                                 context, &
                                                 info, &
                                                 error_msg, &
                                                 allow_derived, &
                                                 any_element)
            type(ast_arena_t), intent(in) :: arena
            type(array_slice_node), intent(in) :: slice_node
            type(lowering_context_t), intent(in) :: context
            type(array_section_info_t), intent(out) :: info
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in), optional :: allow_derived
            logical, intent(in), optional :: any_element
        end subroutine describe_array_section
        logical module function actual_is_rank1_section_view(arena, &
                                                             node_index, &
                                                             context) result(is_view)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function actual_is_rank1_section_view
        integer(c_int64_t) module function array_section_total_elements(info) result(total)
            type(array_section_info_t), intent(in) :: info
        end function array_section_total_elements
        integer(c_int64_t) module function array_section_source_linear_index(info, &
                                                                             linear_index) result(source_linear)
            type(array_section_info_t), intent(in) :: info
            integer(c_int64_t), intent(in) :: linear_index
        end function array_section_source_linear_index
        module subroutine lower_array_section_element_from_info(info, &
                                                                linear_index, &
                                                                context, &
                                                                value, &
                                                                error_msg)
            type(array_section_info_t), intent(in) :: info
            integer(c_int64_t), intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_section_element_from_info
        module subroutine lower_runtime_array_section_element_address_operand(arena, &
                                                                              slice_node, &
                                                                              linear_index, &
                                                                              context, &
                                                                              element_address, &
                                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_slice_node), intent(in) :: slice_node
            type(lr_operand_desc_t), intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: element_address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_array_section_element_address_operand
        recursive integer module function array_expression_symbol(arena, &
                                                                  node_index, &
                                                                  context) result(symbol_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function array_expression_symbol
        module subroutine emit_array_section_print_items(arena, &
                                                         slice_node, &
                                                         context, &
                                                         handled, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_slice_node), intent(in) :: slice_node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_section_print_items
        module subroutine emit_whole_array_print_items(arena, &
                                                       expr_index, &
                                                       context, &
                                                       handled, &
                                                       error_msg, &
                                                       prev_is_char)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in), optional :: prev_is_char
        end subroutine emit_whole_array_print_items
        module subroutine emit_typed_array_print_value(context, vk, value, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(in) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_typed_array_print_value
        logical module function array_valued_call_result(arena, &
                                                         context, &
                                                         name) result(is_array)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function array_valued_call_result
        recursive integer module function whole_array_expr_shape_symbol(arena, &
                                                                        expr_index, &
                                                                        context) result(sym)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(in) :: context
        end function whole_array_expr_shape_symbol
        recursive integer module function whole_array_expr_constructor_extent(arena, &
                                                                              expr_index) result(extent)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
        end function whole_array_expr_constructor_extent
        recursive logical module function whole_array_expr_is_logical(arena, &
                                                                      expr_index) result(is_logical)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
        end function whole_array_expr_is_logical
        module subroutine emit_array_literal_print_items(arena, &
                                                         expr_index, &
                                                         context, &
                                                         handled, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_literal_print_items
        integer module function cached_array_expression_symbol(context, &
                                                               expr_index) result(symbol_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: expr_index
        end function cached_array_expression_symbol
        module subroutine drop_stale_array_expression_cache(context, max_symbol)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: max_symbol
        end subroutine drop_stale_array_expression_cache
        module subroutine cache_array_expression_symbol(context, expr_index, symbol_index)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: expr_index
            integer, intent(in) :: symbol_index
        end subroutine cache_array_expression_symbol
        module subroutine create_array_expression_temp(context, &
                                                       element_kind, &
                                                       array_size, &
                                                       character_length, &
                                                       symbol_index, &
                                                       error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: element_kind
            integer, intent(in) :: array_size
            integer, intent(in) :: character_length
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine create_array_expression_temp
        module subroutine materialize_array_expression(arena, expr_index, &
                                                       context, symbol_index, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_array_expression
        integer module function promoted_numeric_kind(left, right) result(kind)
            integer, intent(in) :: left, right
        end function promoted_numeric_kind
        module subroutine symbol_static_shape(context, symbol_index, rank, &
                                              extents)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
            integer, intent(out) :: rank
            integer, intent(out) :: extents(ARRAY_EXPR_MAX_RANK)
        end subroutine symbol_static_shape
        recursive module subroutine array_expression_static_shape(arena, &
                                                                  expr_index, &
                                                                  context, rank, &
                                                                  extents)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: rank
            integer, intent(out) :: extents(ARRAY_EXPR_MAX_RANK)
        end subroutine array_expression_static_shape
        recursive integer module function array_expression_rank(arena, &
                                                                expr_index, &
                                                                context) result(rank)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(in) :: context
        end function array_expression_rank
        logical module function is_elementwise_call(arena, expr_index, context) &
                result(is_elementwise)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(in) :: context
        end function is_elementwise_call
        recursive integer module function array_expression_element_kind(arena, &
                                                                        expr_index, &
                                                                        context) &
                result(kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: expr_index
            type(lowering_context_t), intent(in) :: context
        end function array_expression_element_kind
        module subroutine describe_fixed_rank1_vector_gather(arena, &
                                                             node_index, &
                                                             context, &
                                                             source_index, &
                                                             index_vector_index, &
                                                             extent, &
                                                             handled, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: source_index
            integer, intent(out) :: index_vector_index
            integer, intent(out) :: extent
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine describe_fixed_rank1_vector_gather
        logical module function is_fixed_rank1_vector_gather_candidate(arena, &
                                                                       node_index, &
                                                                       context) result(candidate)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_fixed_rank1_vector_gather_candidate
        module subroutine emit_fixed_vector_subscript_check(context, &
                                                            raw_index, &
                                                            source_lower, &
                                                            source_upper, &
                                                            linear_index, &
                                                            error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: raw_index
            integer, intent(in) :: source_lower
            integer, intent(in) :: source_upper
            type(lr_operand_desc_t), intent(out) :: linear_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_fixed_vector_subscript_check
        module subroutine build_array_expression(context, &
                                                 target_symbol_index, &
                                                 expr_index, &
                                                 plan, &
                                                 error_msg)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: expr_index
            type(array_expr_plan_t), intent(out) :: plan
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine build_array_expression
        module subroutine validate_conformability(plan, error_msg)
            type(array_expr_plan_t), intent(in) :: plan
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine validate_conformability
        module subroutine emit_array_expression_assignment(arena, &
                                                           plan, &
                                                           context, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_expr_plan_t), intent(in) :: plan
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_expression_assignment
        recursive module subroutine lower_array_elementwise_value(arena, &
                                                                  node_index, &
                                                                  target_symbol_index, &
                                                                  linear_index, &
                                                                  context, &
                                                                  value, &
                                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_elementwise_value
        logical module function is_comparison_operator(source_op) result(is_compare)
            character(len=*), intent(in) :: source_op
        end function is_comparison_operator
        logical module function is_elementwise_array_operand(context, &
                                                             symbol_index) result(is_operand)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
        end function is_elementwise_array_operand
        integer module function effective_array_extent(context, symbol_index) result(n)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
        end function effective_array_extent
        module subroutine ensure_array_shapes_match(context, &
                                                    target_symbol_index, &
                                                    source_symbol_index, &
                                                    error_msg)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: source_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine ensure_array_shapes_match
        module subroutine load_array_linear_element(context, &
                                                    symbol_index, &
                                                    linear_index, &
                                                    value, &
                                                    error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer(c_int64_t), intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_array_linear_element
        module subroutine lower_array_section_assignment(arena, &
                                                         node, &
                                                         target, &
                                                         context, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(array_slice_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_section_assignment
        logical module function is_call_or_subscript_array_section(arena, &
                                                                   target, &
                                                                   context) result(is_section)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(in) :: context
        end function is_call_or_subscript_array_section
        module subroutine lower_call_or_subscript_section_assignment(arena, &
                                                                     node, &
                                                                     target, &
                                                                     context, &
                                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_call_or_subscript_section_assignment
        integer module function array_section_base_identifier(arena, &
                                                              target, &
                                                              context) result(base_index)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(in) :: context
        end function array_section_base_identifier
        module subroutine lower_runtime_array_section_extent(arena, &
                                                             target, &
                                                             tinfo, &
                                                             context, &
                                                             extent, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_slice_node), intent(in) :: target
            type(array_section_info_t), intent(in) :: tinfo
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: extent
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_array_section_extent
        module subroutine store_array_linear_element(context, &
                                                     symbol_index, &
                                                     linear_index, &
                                                     value, &
                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer(c_int64_t), intent(in) :: linear_index
            type(lr_operand_desc_t), intent(in) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_array_linear_element
        module subroutine store_array_element_at_operand(context, &
                                                         symbol_index, &
                                                         index_value, &
                                                         value, &
                                                         error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: index_value
            type(lr_operand_desc_t), intent(in) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_array_element_at_operand
        module subroutine load_array_element_at_operand(context, &
                                                        symbol_index, &
                                                        index_value, &
                                                        value, &
                                                        error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: index_value
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_array_element_at_operand
        module subroutine load_i32_array_element(context, &
                                                 symbol_index, &
                                                 index1, &
                                                 value, &
                                                 error_msg, &
                                                 index2, &
                                                 index3, &
                                                 index4)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer(c_int64_t), intent(in) :: index1
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            integer(c_int64_t), intent(in), optional :: index2
            integer(c_int64_t), intent(in), optional :: index3
            integer(c_int64_t), intent(in), optional :: index4
        end subroutine load_i32_array_element
        module subroutine materialize_bare_dimension_array(arena, &
                                                           target, &
                                                           context, &
                                                           symbol_index, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_bare_dimension_array
        module subroutine lower_array_element_assignment(arena, &
                                                         node, &
                                                         target, &
                                                         context, &
                                                         value, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_element_assignment
        module subroutine lower_runtime_descriptor_array_element_address(context, &
                                                                         symbol_index, &
                                                                         linear_index, &
                                                                         element_address, &
                                                                         error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: element_address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_descriptor_array_element_address
        module subroutine emit_array_value_load(context, &
                                                value_kind, &
                                                addr, &
                                                value, &
                                                error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            type(lr_operand_desc_t), intent(in) :: addr
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_value_load
        module subroutine lower_i32_array_element_address(arena, &
                                                          node, &
                                                          context, &
                                                          element_address, &
                                                          error_msg, &
                                                          feature)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: element_address
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: feature
        end subroutine lower_i32_array_element_address
        module subroutine lower_array_element_linear_index(arena, &
                                                           node, &
                                                           context, &
                                                           symbol_index, &
                                                           linear_index, &
                                                           error_msg, &
                                                           feature)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: linear_index
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in) :: feature
        end subroutine lower_array_element_linear_index
        module subroutine lower_array_element_address_for_kind(arena, &
                                                               node, &
                                                               context, &
                                                               vk, &
                                                               element_address, &
                                                               error_msg, &
                                                               feature)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(out) :: element_address
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: feature
        end subroutine lower_array_element_address_for_kind
        module subroutine lower_real_array_element_address(arena, &
                                                           node, &
                                                           context, &
                                                           vk, &
                                                           element_address, &
                                                           error_msg, &
                                                           feature)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(out) :: element_address
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: feature
        end subroutine lower_real_array_element_address
        recursive module subroutine validate_i32_array_subscript(arena, &
                                                                 node_index, &
                                                                 context, &
                                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine validate_i32_array_subscript
        module subroutine unsupported_array_subscript(arena, &
                                                      node_index, &
                                                      detail, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: detail
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine unsupported_array_subscript
        module subroutine unsupported_expression_node(arena, node_index, &
                                                      kind_text, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: kind_text
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine unsupported_expression_node
        module subroutine lower_bound_intrinsic_assignment(arena, &
                                                           rhs, &
                                                           symbol_index, &
                                                           context, &
                                                           handled, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: rhs
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_bound_intrinsic_assignment
        module subroutine lower_locate_array_assignment(arena, &
                                                        rhs, &
                                                        symbol_index, &
                                                        context, &
                                                        handled, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: rhs
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_locate_array_assignment
        module subroutine lower_dim_reduction_assignment(arena, &
                                                         rhs, &
                                                         symbol_index, &
                                                         context, &
                                                         handled, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: rhs
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_dim_reduction_assignment
        module subroutine convert_element_kind(context, value, from_kind, &
                                               to_kind, converted, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: value
            integer, intent(in) :: from_kind, to_kind
            type(lr_operand_desc_t), intent(out) :: converted
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine convert_element_kind
        module subroutine split_reduction_args(arena, rhs, source_arg, dim_arg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: rhs
            integer, intent(out) :: source_arg
            integer, intent(out) :: dim_arg
        end subroutine split_reduction_args
        integer module function reduction_mask_argument(arena, rhs) result(mask_arg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: rhs
        end function reduction_mask_argument
        module subroutine dim_reduction_array_symbol(arena, idx, context, sym)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: sym
        end subroutine dim_reduction_array_symbol
    end interface
    interface
        logical module function declaration_is_parameter_assumed_size_array(node, &
                                                                            context) result(is_match)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function declaration_is_parameter_assumed_size_array
        module subroutine get_parameter_assumed_size_extent(node, &
                                                            context, &
                                                            array_size, &
                                                            error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: array_size
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine get_parameter_assumed_size_extent
        module subroutine lower_assumed_size_declaration(node, &
                                                         context, &
                                                         value_kind, &
                                                         error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_assumed_size_declaration
        module subroutine lower_assumed_rank_declaration(node, &
                                                         context, &
                                                         value_kind, &
                                                         error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_assumed_rank_declaration
        module subroutine resolve_assumed_rank(context, proc_name, param_name, rank, ok)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: proc_name
            character(len=*), intent(in) :: param_name
            integer, intent(out) :: rank
            logical, intent(out) :: ok
        end subroutine resolve_assumed_rank
        module subroutine lower_assumed_shape_declaration(node, &
                                                          context, &
                                                          value_kind, &
                                                          error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_assumed_shape_declaration
        module subroutine assumed_shape_lower_bounds(node, &
                                                     context, &
                                                     dim_count, &
                                                     lowers, &
                                                     error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: dim_count
            integer, intent(out) :: lowers(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine assumed_shape_lower_bounds
        module subroutine resolve_assumed_shape_extents(context, &
                                                        proc_name, &
                                                        param_name, &
                                                        dim_count, &
                                                        extents, &
                                                        ok)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: proc_name
            character(len=*), intent(in) :: param_name
            integer, intent(in) :: dim_count
            integer, intent(out) :: extents(:)
            logical, intent(out) :: ok
        end subroutine resolve_assumed_shape_extents
        integer module function proc_param_position(arena, &
                                                    proc_name, &
                                                    param_name) result(pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: proc_name
            character(len=*), intent(in) :: param_name
        end function proc_param_position
        logical module function call_is_within_proc(arena, &
                                                    node_index, &
                                                    proc_name) result(within)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: proc_name
        end function call_is_within_proc
        logical module function call_targets_proc(arena, &
                                                  node_index, &
                                                  proc_name, &
                                                  call_name, &
                                                  arg_indices) result(matches)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: proc_name
            character(len=:), allocatable, intent(out) :: call_name
            integer, allocatable, intent(out) :: arg_indices(:)
        end function call_targets_proc
        logical module function call_name_reaches_proc(arena, &
                                                       call_name, &
                                                       proc_name) result(reaches)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: call_name
            character(len=*), intent(in) :: proc_name
        end function call_name_reaches_proc
        logical module function proc_pointer_binds_target(arena, &
                                                          ptr_name, &
                                                          proc_name) result(binds)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: ptr_name
            character(len=*), intent(in) :: proc_name
        end function proc_pointer_binds_target
        module subroutine array_decl_extents(context, var_name, dim_count, extents, ok)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: var_name
            integer, intent(in) :: dim_count
            integer, intent(out) :: extents(:)
            logical, intent(out) :: ok
        end subroutine array_decl_extents
        module subroutine base_array_decl_shape(context, &
                                                var_name, &
                                                max_rank, &
                                                rank, &
                                                lowers, &
                                                extents, &
                                                ok)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: var_name
            integer, intent(in) :: max_rank
            integer, intent(out) :: rank
            integer(c_int64_t), intent(out) :: lowers(:)
            integer(c_int64_t), intent(out) :: extents(:)
            logical, intent(out) :: ok
        end subroutine base_array_decl_shape
        module subroutine section_actual_decl_extents(context, &
                                                      actual_index, &
                                                      dim_count, &
                                                      extents, &
                                                      ok)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: actual_index
            integer, intent(in) :: dim_count
            integer, intent(out) :: extents(:)
            logical, intent(out) :: ok
        end subroutine section_actual_decl_extents
        module subroutine section_bound_const(arena, &
                                              context, &
                                              node_index, &
                                              default_value, &
                                              bound_value, &
                                              ok)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: node_index
            integer(c_int64_t), intent(in) :: default_value
            integer(c_int64_t), intent(out) :: bound_value
            logical, intent(out) :: ok
        end subroutine section_bound_const
        module function declaration_named(arena, node_index, var_name) result(decl)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: var_name
            type(declaration_node), pointer :: decl
        end function declaration_named
        module subroutine get_array_bounds(node, &
                                           context, &
                                           array_lower_bound, &
                                           array_size, &
                                           error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: array_lower_bound
            integer, intent(out) :: array_size
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine get_array_bounds
        recursive module subroutine eval_i32_constant(arena, &
                                                      node_index, &
                                                      context, &
                                                      constant_value, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_i32_constant
        recursive module subroutine fold_scoped_i32_name(arena, &
                                                         context, &
                                                         reference_index, &
                                                         name, &
                                                         constant_value, &
                                                         found, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: reference_index
            character(len=*), intent(in) :: name
            integer(c_int64_t), intent(out) :: constant_value
            logical, intent(out) :: found
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_scoped_i32_name
        recursive module subroutine fold_i32_binding(arena, &
                                                     context, &
                                                     binding, &
                                                     constant_value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            type(declaration_binding_t), intent(in) :: binding
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fold_i32_binding
        module subroutine eval_kind_inquiry_constant(arena, &
                                                     node, &
                                                     context, &
                                                     constant_value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_kind_inquiry_constant
        pure integer(c_int64_t) module function value_kind_number(value_kind) result(k)
            integer, intent(in) :: value_kind
        end function value_kind_number
        module subroutine eval_kind_of_arg(arena, &
                                           node, &
                                           context, &
                                           constant_value, &
                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: constant_value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine eval_kind_of_arg
        module subroutine kind_of_literal(arena, node_index, context, k, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(out) :: k
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine kind_of_literal
        module subroutine define_declared_array_symbol(context, &
                                                       node, &
                                                       name, &
                                                       array_lower_bound, &
                                                       array_size, &
                                                       value_kind, &
                                                       error_msg, &
                                                       assumed_extents, &
                                                       assumed_lowers, &
                                                       is_assumed_size)
            type(lowering_context_t), intent(inout) :: context
            type(declaration_node), intent(in) :: node
            character(len=*), intent(in) :: name
            integer, intent(in) :: array_lower_bound
            integer, intent(in) :: array_size
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: assumed_extents(:)
            integer, intent(in), optional :: assumed_lowers(:)
            logical, intent(in), optional :: is_assumed_size
        end subroutine define_declared_array_symbol
        logical module function is_implied_do_constructor(arena, ctor) result(is_implied)
            type(ast_arena_t), intent(in) :: arena
            type(array_literal_node), intent(in) :: ctor
        end function is_implied_do_constructor
        module subroutine lower_array_constructor_assignment(arena, &
                                                             ctor, &
                                                             symbol_index, &
                                                             context, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_literal_node), intent(in) :: ctor
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_constructor_assignment
        recursive module subroutine flatten_constructor_elements(arena, &
                                                                 indices, &
                                                                 flat, &
                                                                 error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            integer, allocatable, intent(inout) :: flat(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine flatten_constructor_elements
        module subroutine append_integer_element(values, value)
            integer, allocatable, intent(inout) :: values(:)
            integer, intent(in) :: value
        end subroutine append_integer_element
        logical module function is_whole_array_intrinsic_name(name) result(is_intrinsic)
            character(len=*), intent(in) :: name
        end function is_whole_array_intrinsic_name
        logical module function assignment_rhs_is_reshape(arena, node) result(is_reshape)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
        end function assignment_rhs_is_reshape
        module subroutine lower_array_whole_assignment(arena, &
                                                       node, &
                                                       symbol_index, &
                                                       context, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_whole_assignment
        recursive logical module function is_scalar_broadcast_rhs(arena, &
                                                                  node_index, &
                                                                  context) result(scalar)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_scalar_broadcast_rhs
        module subroutine lower_shape_intrinsic_element(arena, &
                                                        node, &
                                                        target_symbol_index, &
                                                        linear_index, &
                                                        context, &
                                                        value, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: target_symbol_index
            integer, intent(in) :: linear_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_shape_intrinsic_element
        module subroutine lower_array_size_intrinsic_i64(arena, &
                                                         node, &
                                                         context, &
                                                         value, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_size_intrinsic_i64
        module subroutine lower_array_size_intrinsic(arena, &
                                                     node, &
                                                     context, &
                                                     value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_size_intrinsic
        module subroutine lower_array_reduction_intrinsic(arena, &
                                                          node, &
                                                          context, &
                                                          value, &
                                                          error_msg, &
                                                          reduction_name)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in) :: reduction_name
        end subroutine lower_array_reduction_intrinsic
        module subroutine lower_section_reduction(arena, &
                                                  slice_node, &
                                                  context, &
                                                  value, &
                                                  reduction_name, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(array_slice_node), intent(in) :: slice_node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=*), intent(in) :: reduction_name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_section_reduction
        module subroutine resolve_i32_array_argument(arena, &
                                                     node, &
                                                     arg_pos, &
                                                     context, &
                                                     intrinsic_name, &
                                                     arg_role, &
                                                     symbol_index, &
                                                     error_msg, &
                                                     allow_complex, &
                                                     allow_logical)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: arg_pos
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: intrinsic_name
            character(len=*), intent(in) :: arg_role
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in), optional :: allow_complex
            logical, intent(in), optional :: allow_logical
        end subroutine resolve_i32_array_argument
        module subroutine lower_matmul_vector_assignment(a_index, &
                                                         b_index, &
                                                         target_index, &
                                                         context, &
                                                         error_msg)
            integer, intent(in) :: a_index, b_index, target_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_matmul_vector_assignment
        logical module function merge_mask_is_scalar(arena, &
                                                     mask_index, &
                                                     context) result(is_scalar)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: mask_index
            type(lowering_context_t), intent(in) :: context
        end function merge_mask_is_scalar
        integer module function mask_extent(arena, mask_index, context) result(extent)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: mask_index
            type(lowering_context_t), intent(in) :: context
        end function mask_extent
        integer module function pack_mask_index(arena, call_index) result(mask_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: call_index
        end function pack_mask_index
        integer(c_int64_t) module function reshape_target_slot(order_perm, &
                                                               symbol_index, &
                                                               context, &
                                                               slot) result(target_slot)
            integer, intent(in) :: order_perm(:)
            integer, intent(in) :: symbol_index
            type(lowering_context_t), intent(in) :: context
            integer(c_int64_t), intent(in) :: slot
        end function reshape_target_slot
        module subroutine resolve_reshape_args(arena, &
                                               rhs, &
                                               source_index, &
                                               shape_index, &
                                               pad_index, &
                                               order_index, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: rhs
            integer, intent(out) :: source_index
            integer, intent(out) :: shape_index
            integer, intent(out) :: pad_index
            integer, intent(out) :: order_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine resolve_reshape_args
        module subroutine reshape_keyword_arg(arena, arg_index, kw_name, kw_value)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: arg_index
            character(len=:), allocatable, intent(out) :: kw_name
            integer, intent(out) :: kw_value
        end subroutine reshape_keyword_arg
        module subroutine resolve_shape_of_symbol(arena, &
                                                  shape_index, &
                                                  context, &
                                                  shape_sym, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: shape_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: shape_sym
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine resolve_shape_of_symbol
    end interface
    interface
        integer(c_int64_t) module function assumed_shape_dim_field_offset(dim, &
                                                                          field) result(offset)
            integer, intent(in) :: dim
            integer(c_int64_t), intent(in) :: field
        end function assumed_shape_dim_field_offset
        integer(c_int32_t) module function assumed_shape_element_type(value_kind) result(element_type)
            integer, intent(in) :: value_kind
        end function assumed_shape_element_type
        integer module function assumed_shape_actual_symbol(arena, &
                                                            node_index, &
                                                            context) result(symbol_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
        end function assumed_shape_actual_symbol
        logical module function assumed_shape_empty_constructor(arena, &
                                                                node_index) result(is_empty)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function assumed_shape_empty_constructor
        integer module function declared_dimension_count(context, var_name) result(rank)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: var_name
        end function declared_dimension_count
        module subroutine store_descriptor_i32(context, &
                                               value, &
                                               descriptor, &
                                               offset, &
                                               error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer(c_int32_t), intent(in) :: value
            type(lr_operand_desc_t), intent(in) :: descriptor
            integer(c_int64_t), intent(in) :: offset
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_descriptor_i32
        recursive logical module function section_bound_has_user_function(arena, &
                                                                          node_index) result(found)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function section_bound_has_user_function
        module subroutine bind_assumed_rank_descriptor_params(arena, &
                                                              param_indices, &
                                                              body_indices, &
                                                              context, &
                                                              callee_name, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            integer, allocatable, intent(in) :: body_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: callee_name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_assumed_rank_descriptor_params
        logical module function assumed_shape_descriptor_forward_actual(arena, &
                                                                        node_index, &
                                                                        context, &
                                                                        source_symbol) result(is_forward)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(out) :: source_symbol
        end function assumed_shape_descriptor_forward_actual
        integer module function assumed_shape_actual_rank(arena, &
                                                          node_index, &
                                                          context) result(rank)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
        end function assumed_shape_actual_rank
        module subroutine bind_assumed_shape_descriptor_params(arena, &
                                                               param_indices, &
                                                               context, &
                                                               callee_name, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: param_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: callee_name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_assumed_shape_descriptor_params
        module subroutine read_runtime_dim_extent(context, &
                                                  sym_index, &
                                                  dim, &
                                                  extent_i32, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: sym_index
            integer, intent(in) :: dim
            type(lr_operand_desc_t), intent(out) :: extent_i32
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine read_runtime_dim_extent
        module subroutine build_assumed_shape_descriptor(arena, &
                                                         node_index, &
                                                         context, &
                                                         rank, &
                                                         callee_name, &
                                                         param_pos, &
                                                         descriptor, &
                                                         error_msg, &
                                                         assumed_rank)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: rank
            character(len=*), intent(in) :: callee_name
            integer, intent(in) :: param_pos
            type(lr_operand_desc_t), intent(out) :: descriptor
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in), optional :: assumed_rank
        end subroutine build_assumed_shape_descriptor
    end interface
    interface
        module subroutine flush_data_statements(arena, &
                                                body_indices, &
                                                context, &
                                                error_msg, &
                                                zero_fill)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in) :: zero_fill
        end subroutine flush_data_statements
        logical module function is_data_statement_at(arena, idx)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_data_statement_at
        logical module function is_suppressed_assignment_at(arena, idx)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_suppressed_assignment_at
        logical module function is_specification_statement_at(arena, idx)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_specification_statement_at
        module subroutine lower_data_statement(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(data_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_data_statement
        recursive integer module function data_object_array_base_sym(arena, &
                                                                     obj_index, &
                                                                     context) result(sym)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: obj_index
            type(lowering_context_t), intent(inout) :: context
        end function data_object_array_base_sym
        logical module function is_data_section_object(arena, idx)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_data_section_object
        logical module function is_data_implied_do(arena, idx)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_data_implied_do
        logical module function is_array_element_object(arena, idx)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: idx
        end function is_array_element_object
        module subroutine check_data_statement_restrictions(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_data_statement_restrictions
        logical module function data_object_has_null_value(arena, node, object_position)
            type(ast_arena_t), intent(in) :: arena
            type(data_statement_node), intent(in) :: node
            integer, intent(in) :: object_position
        end function data_object_has_null_value
        integer module function declaration_index_for_name(arena, name) result(idx)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function declaration_index_for_name
    end interface
    interface
        integer module function resolve_concat_operand(arena, &
                                                       node_index, &
                                                       context, &
                                                       out_name, &
                                                       operand_is_literal, &
                                                       error_msg, &
                                                       operand_is_call, &
                                                       operand_is_view) result(symbol_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            character(len=:), allocatable, intent(out) :: out_name
            logical, intent(out) :: operand_is_literal
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(out), optional :: operand_is_call
            logical, intent(out), optional :: operand_is_view
        end function resolve_concat_operand
        integer module function char_temp_mark(context) result(mark)
            type(lowering_context_t), intent(in) :: context
        end function char_temp_mark
        module subroutine allocate_deferred_char_descriptor(context, &
                                                            descriptor_ptr, &
                                                            data_addr, &
                                                            len_addr, &
                                                            error_msg, &
                                                            capacity_addr, &
                                                            storage_addr)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: descriptor_ptr
            type(lr_operand_desc_t), intent(out) :: data_addr
            type(lr_operand_desc_t), intent(out) :: len_addr
            character(len=:), allocatable, intent(out) :: error_msg
            type(lr_operand_desc_t), intent(out), optional :: capacity_addr
            type(lr_operand_desc_t), intent(out), optional :: storage_addr
        end subroutine allocate_deferred_char_descriptor
        module subroutine release_character_descriptor_storage(context, &
                                                               data_addr, &
                                                               storage_addr, &
                                                               error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: data_addr
            type(lr_operand_desc_t), intent(in) :: storage_addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine release_character_descriptor_storage
        integer module function concat_leaf_static_len(arena, &
                                                       node_index, &
                                                       context) result(static_len)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function concat_leaf_static_len
        module subroutine load_alloc_char_descriptor(context, &
                                                     slot_address, &
                                                     data_ptr, &
                                                     length, &
                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: slot_address
            type(lr_operand_desc_t), intent(out) :: data_ptr
            type(lr_operand_desc_t), intent(out) :: length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_alloc_char_descriptor
        module subroutine store_alloc_char_component(arena, &
                                                     value_index, &
                                                     slot_address, &
                                                     context, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lr_operand_desc_t), intent(in) :: slot_address
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_alloc_char_component
        module subroutine reown_alloc_char_component(context, slot_address, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: slot_address
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reown_alloc_char_component
        module subroutine lower_deferred_folded_literal_assignment(literal_text, &
                                                                   context, &
                                                                   dest_symbol_index, &
                                                                   error_msg)
            character(len=*), intent(in) :: literal_text
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_deferred_folded_literal_assignment
        module subroutine release_char_temps_since(context, mark, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: mark
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine release_char_temps_since
        module subroutine lower_deferred_char_result_call(arena, &
                                                          node, &
                                                          context, &
                                                          dest_symbol_index, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_deferred_char_result_call
        module subroutine lower_deferred_literal_assignment(literal_value, &
                                                            context, &
                                                            dest_symbol_index, &
                                                            error_msg)
            character(len=*), intent(in) :: literal_value
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_deferred_literal_assignment
        module subroutine char_result_call_operands(arena, &
                                                    node_index, &
                                                    context, &
                                                    data_ptr, &
                                                    length, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: data_ptr
            type(lr_operand_desc_t), intent(out) :: length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine char_result_call_operands
        module subroutine lower_print_deferred_char_call(arena, node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_print_deferred_char_call
        module subroutine lower_fixed_concat_assignment(arena, &
                                                        node, &
                                                        context, &
                                                        dest_symbol_index, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_fixed_concat_assignment
        module subroutine lower_deferred_concat_assignment(arena, &
                                                           node, &
                                                           context, &
                                                           dest_symbol_index, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_deferred_concat_assignment
        module subroutine lower_fixed_char_result_call(arena, &
                                                       node, &
                                                       context, &
                                                       dest_symbol_index, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_fixed_char_result_call
    end interface
    interface
        module subroutine lower_derived_whole_assignment(arena, &
                                                         value_index, &
                                                         context, &
                                                         symbol_index, &
                                                         handled, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_whole_assignment
        recursive module subroutine lower_derived_value_into(arena, &
                                                             value_index, &
                                                             context, &
                                                             symbol_index, &
                                                             handled, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_value_into
        module subroutine lower_derived_scalar_copy(context, dest_index, &
                                                    src_index, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_index, src_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_scalar_copy
        integer module function derived_designator_type(arena, node_index, &
                                                        context) result(type_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function derived_designator_type
        module subroutine lower_derived_subobject_assignment(arena, &
                                                             target_index, &
                                                             value_index, &
                                                             type_index, &
                                                             context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: target_index, value_index, type_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_subobject_assignment
        module subroutine define_derived_temporary(context, type_index, &
                                                   symbol_index, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: type_index
            integer, intent(out) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_derived_temporary
        recursive integer module function derived_value_type(arena, &
                                                             node_index, &
                                                             context) &
                result(type_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function derived_value_type
        module subroutine lower_derived_array_whole_assignment(arena, &
                                                               node, &
                                                               context, &
                                                               symbol_index, &
                                                               handled, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_array_whole_assignment
        recursive module subroutine deep_copy_derived_array_element_components(context, &
                                                                     dest_address, &
                                                                     source_address, &
                                                                     type_index, &
                                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: dest_address, source_address
            integer, intent(in) :: type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine deep_copy_derived_array_element_components
        integer module function find_nested_defined_assignment(context, &
                                                               type_index) result(slot)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
        end function find_nested_defined_assignment
        integer module function specific_argument_derived_type(context, &
                                                               fn_index, &
                                                               arg_pos) result(type_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: fn_index, arg_pos
        end function specific_argument_derived_type
        module subroutine lower_derived_constructor_assignment(arena, &
                                                               call_index, &
                                                               context, &
                                                               symbol_index, &
                                                               type_index, &
                                                               handled, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: call_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: type_index
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_constructor_assignment
        logical module function constructor_component_storeable(context, &
                                                                type_index, &
                                                                comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function constructor_component_storeable
        recursive logical module function plain_constructor_type_supported(context, &
                                                                           type_index) result(supported)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
        end function plain_constructor_type_supported
        module subroutine map_constructor_args(arena, &
                                               call_index, &
                                               context, &
                                               type_index, &
                                               comp_value_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: call_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, allocatable, intent(out) :: comp_value_index(:)
        end subroutine map_constructor_args
        logical module function is_safe_constructor_value(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_safe_constructor_value
        module subroutine emit_nested_constructor_at_address(arena, &
                                                             call_index, &
                                                             context, &
                                                             base_address, &
                                                             type_index, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: call_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: base_address
            integer, intent(in) :: type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_nested_constructor_at_address
        logical module function constructor_uses_user_routine(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function constructor_uses_user_routine
    end interface
    interface
        module subroutine component_base_name(arena, node_index, name, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine component_base_name
        logical module function is_derived_constructor_call(arena, &
                                                            node_index, &
                                                            context, &
                                                            type_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
        end function is_derived_constructor_call
        module subroutine extracted_derived_type_name(type_spec, type_name)
            character(len=*), intent(in) :: type_spec
            character(len=:), allocatable, intent(out) :: type_name
        end subroutine extracted_derived_type_name
        integer module function find_derived_type(context, name) result(type_index)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function find_derived_type
        integer module function find_canonical_derived_type(context, &
                                                            name, &
                                                            identity) result(type_index)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            character(len=*), intent(in), optional :: identity
        end function find_canonical_derived_type
        integer module function find_derived_type_identity(context, &
                                                           identity) result(type_index)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: identity
        end function find_derived_type_identity
        integer module function find_derived_component(context, &
                                                       type_index, &
                                                       name) result(component_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            character(len=*), intent(in) :: name
        end function find_derived_component
        logical module function fmod_module_was_imported(context, &
                                                         module_name) result(seen)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: module_name
        end function fmod_module_was_imported
        module function integer_text(value) result(text)
            integer, intent(in) :: value
            character(len=:), allocatable :: text
        end function integer_text
        integer module function fmod_token_count(text) result(count)
            character(len=:), allocatable, intent(in) :: text
        end function fmod_token_count
        logical module function module_defined_in_unit(arena, module_lowered)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: module_lowered
        end function module_defined_in_unit
        logical module function is_intrinsic_module(name)
            character(len=*), intent(in) :: name
        end function is_intrinsic_module
        module function find_fmod_on_path(context, name) result(path)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            character(len=:), allocatable :: path
        end function find_fmod_on_path
        logical module function use_only_wants(use_node, name)
            type(use_statement_node), intent(in) :: use_node
            character(len=*), intent(in) :: name
        end function use_only_wants
        logical module function fmod_exports_name(info, name)
            type(module_info_t), intent(in) :: info
            character(len=*), intent(in) :: name
        end function fmod_exports_name
        logical module function module_declares_interface_procedure(arena, mod_node, name)
            type(ast_arena_t), intent(in) :: arena
            type(module_node), intent(in) :: mod_node
            character(len=*), intent(in) :: name
        end function module_declares_interface_procedure
        logical module function module_procedure_named(arena, mod_node, name)
            type(ast_arena_t), intent(in) :: arena
            type(module_node), intent(in) :: mod_node
            character(len=*), intent(in) :: name
        end function module_procedure_named
        module subroutine lower_program_body(arena, program, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(program_node), intent(in) :: program
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_program_body
        module subroutine find_module_in_arena(arena, module_lowered, module_index)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: module_lowered
            integer, intent(out) :: module_index
        end subroutine find_module_in_arena
        module subroutine lower_derived_whole_assignment_diagnostic(arena, &
                                                                    node, &
                                                                    context, &
                                                                    symbol_index, &
                                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_whole_assignment_diagnostic
        integer module function declaration_derived_type_index(context, &
                                                               node) result(type_index)
            type(lowering_context_t), intent(in) :: context
            type(declaration_node), intent(in) :: node
        end function declaration_derived_type_index
        logical module function is_derived_type_spec(type_spec)
            character(len=*), intent(in) :: type_spec
        end function is_derived_type_spec
        logical module function fmod_derived_type_dependencies_available(dtype, &
                                                                         context) result(available)
            type(fmod_derived_type_t), intent(in) :: dtype
            type(lowering_context_t), intent(in) :: context
        end function fmod_derived_type_dependencies_available
        logical module function same_operator_name(lhs, rhs)
            character(len=*), intent(in) :: lhs, rhs
        end function same_operator_name
        logical module function module_exports_procedure(arena, module_name, name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: module_name
            character(len=*), intent(in) :: name
        end function module_exports_procedure
        logical module function is_class_derived_type_spec(type_spec)
            character(len=*), intent(in) :: type_spec
        end function is_class_derived_type_spec
        logical module function module_exports_operator(arena, module_name, name)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: module_name
            character(len=*), intent(in) :: name
        end function module_exports_operator
        logical module function declaration_is_class_polymorphic(node)
            type(declaration_node), intent(in) :: node
        end function declaration_is_class_polymorphic
        logical module function declaration_is_class_pointer(node)
            type(declaration_node), intent(in) :: node
        end function declaration_is_class_pointer
        logical module function module_exports_name(arena, export_idx, context, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: export_idx
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function module_exports_name
        recursive module subroutine import_module_from_fmod(use_node, &
                                                            context, &
                                                            error_msg, &
                                                            tolerate_missing)
            type(use_statement_node), intent(in) :: use_node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            logical, intent(in), optional :: tolerate_missing
        end subroutine import_module_from_fmod
        module subroutine import_module_derived_types(arena, use_node, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(use_statement_node), intent(in) :: use_node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine import_module_derived_types
    end interface
    interface
        module subroutine component_default_words(context, &
                                                  type_index, &
                                                  comp_index, &
                                                  words, &
                                                  error_msg)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
            integer(c_int64_t), allocatable, intent(out) :: words(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine component_default_words
        integer module function component_slot_width(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_slot_width
        integer module function nested_element_count(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function nested_element_count
        logical module function component_is_alloc_array(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_is_alloc_array
        integer module function component_alloc_rank_at(context, &
                                                        type_index, &
                                                        comp_index) result(rank)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index, comp_index
        end function component_alloc_rank_at
        logical module function component_is_allocatable(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_is_allocatable
        logical module function component_is_polymorphic(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_is_polymorphic
        logical module function component_is_alloc_char(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_is_alloc_char
        logical module function component_is_fixed_char_array(context, &
                                                              type_index, &
                                                              comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_is_fixed_char_array
        logical module function component_is_pointer(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_is_pointer
        logical module function component_is_indirect(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_is_indirect
        integer module function component_kind(context, type_index, comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_kind
        recursive integer module function total_component_slots(context, &
                                                                type_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
        end function total_component_slots
        recursive integer module function component_start_slot(context, &
                                                               type_index, &
                                                               comp_index)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function component_start_slot
        module subroutine init_derived_component_defaults(context, &
                                                          symbol_index, &
                                                          type_index, &
                                                          error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine init_derived_component_defaults
        recursive module subroutine store_type_default_slots(context, &
                                                             symbol_index, &
                                                             outer_slots, &
                                                             type_index, &
                                                             base_slot, &
                                                             error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: outer_slots
            integer, intent(in) :: type_index
            integer, intent(in) :: base_slot
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_type_default_slots
        recursive module subroutine fill_type_default_slots(context, &
                                                            type_index, &
                                                            base_slot, &
                                                            slots)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: base_slot
            integer(c_int32_t), intent(inout) :: slots(:)
        end subroutine fill_type_default_slots
        module subroutine lower_derived_type_declaration(node, &
                                                         context, &
                                                         derived_type_index, &
                                                         error_msg)
            type(declaration_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: derived_type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_type_declaration
        module subroutine lower_allocate_derived_array(arena, &
                                                       size_index1, &
                                                       size_index2, &
                                                       symbol_index, &
                                                       context, &
                                                       error_msg, &
                                                       dynamic_type_index, &
                                                       size_index3, &
                                                       size_index4)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: size_index1, size_index2, symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: dynamic_type_index
            integer, intent(in), optional :: size_index3
            integer, intent(in), optional :: size_index4
        end subroutine lower_allocate_derived_array
        logical module function constructor_call_is_argumentless(arena, call_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: call_index
        end function constructor_call_is_argumentless
        module subroutine alloc_array_component_descriptor(arena, &
                                                           access_index, &
                                                           context, &
                                                           desc_addr, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: desc_addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine alloc_array_component_descriptor
        module subroutine lower_alloc_array_component_size(arena, &
                                                           arg_index, &
                                                           context, &
                                                           value, &
                                                           handled, &
                                                           error_msg, &
                                                           dim_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: arg_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: dim_index
        end subroutine lower_alloc_array_component_size
        module subroutine lower_fixed_char_component_size(arena, &
                                                          array_index, &
                                                          dim_index, &
                                                          context, &
                                                          value, &
                                                          handled, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: array_index, dim_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_fixed_char_component_size
        module subroutine resolve_component_ref(arena, &
                                                access_index, &
                                                context, &
                                                symbol_index, &
                                                type_index, &
                                                component_index, &
                                                comp_name, &
                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: symbol_index, type_index, component_index
            character(len=:), allocatable, intent(out) :: comp_name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine resolve_component_ref
        module subroutine resolve_derived_array_component(arena, &
                                                          access_index, &
                                                          context, &
                                                          symbol_index, &
                                                          type_index, &
                                                          component_index, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: symbol_index, type_index, component_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine resolve_derived_array_component
        logical module function component_access_is_derived_array(arena, &
                                                                  access_index, &
                                                                  context) result(is_projection)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index
            type(lowering_context_t), intent(in) :: context
        end function component_access_is_derived_array
        integer module function derived_array_component_extent(context, &
                                                               symbol_index) result(extent)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
        end function derived_array_component_extent
        module subroutine derived_array_component_address_at(context, &
                                                             symbol_index, &
                                                             type_index, &
                                                             component_index, &
                                                             linear_index, &
                                                             addr, &
                                                             error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index, type_index, component_index
            type(lr_operand_desc_t), intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine derived_array_component_address_at
        module subroutine load_derived_array_component_linear(context, &
                                                              symbol_index, &
                                                              type_index, &
                                                              component_index, &
                                                              linear_index, &
                                                              value, &
                                                              error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index, type_index, component_index
            integer, intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_derived_array_component_linear
        module subroutine component_element_address_at(context, &
                                                       symbol_index, &
                                                       type_index, &
                                                       component_index, &
                                                       zero_based, &
                                                       addr, &
                                                       error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index, type_index, component_index
            integer, intent(in) :: zero_based
            type(lr_operand_desc_t), intent(out) :: addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine component_element_address_at
        module subroutine lower_derived_component_element_assignment(arena, &
                                                                     node, &
                                                                     target, &
                                                                     context, &
                                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(call_or_subscript_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_component_element_assignment
        module subroutine method_call_info(arena, &
                                           node, &
                                           context, &
                                           base_var_index, &
                                           impl_name, &
                                           pass_name, &
                                           found, &
                                           error_msg, &
                                           receiver_symbol, &
                                           binding_slot, &
                                           receiver_type)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: base_var_index
            character(len=:), allocatable, intent(out) :: impl_name
            character(len=:), allocatable, intent(out) :: pass_name
            logical, intent(out) :: found
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(out), optional :: receiver_symbol
            integer, intent(out), optional :: binding_slot
            integer, intent(out), optional :: receiver_type
        end subroutine method_call_info
        integer module function impl_pass_position(arena, &
                                                   impl_name, &
                                                   pass_name, &
                                                   pass_arg) result(pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: impl_name
            character(len=*), intent(in) :: pass_name
            logical, intent(in) :: pass_arg
        end function impl_pass_position
        integer module function resolved_impl_pass_position(arena, &
                                                            impl_name, &
                                                            pass_name, &
                                                            pass_arg, &
                                                            context) result(pos)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: impl_name, pass_name
            logical, intent(in) :: pass_arg
            type(lowering_context_t), intent(in) :: context
        end function resolved_impl_pass_position
        integer module function proc_component_call_kind(arena, node, context) &
                result(value_kind)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function proc_component_call_kind
        module subroutine lower_proc_component_call(arena, node, context, value, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_proc_component_call
        module subroutine lower_proc_component_subroutine_call(arena, &
                symbol_index, type_index, comp_index, arg_indices, context, &
                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: symbol_index, type_index, comp_index
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_proc_component_subroutine_call
        logical module function is_type_bound_method_call(arena, node, context)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_type_bound_method_call
        integer module function method_call_value_kind(arena, node, context)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function method_call_value_kind
        module function type_info_symbol_name(context, type_index) result(symbol)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            character(len=:), allocatable :: symbol
        end function type_info_symbol_name
        module subroutine type_vtable_symbol_name(context, type_index, name)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            character(len=:), allocatable, intent(out) :: name
        end subroutine type_vtable_symbol_name
        module subroutine type_identity(context, type_index, identity, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: type_index
            type(lr_operand_desc_t), intent(out) :: identity
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine type_identity
        module subroutine load_dynamic_identity(context, symbol_index, identity, &
                                                error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: identity
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_dynamic_identity
        module subroutine dynamic_type_info(context, identity, info, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: identity
            type(lr_operand_desc_t), intent(out) :: info
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine dynamic_type_info
        logical module function is_method_subroutine_call(name)
            character(len=*), intent(in) :: name
        end function is_method_subroutine_call
        module subroutine lower_method_subroutine_call(arena, &
                                                       name, &
                                                       arg_indices, &
                                                       context, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, allocatable, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_method_subroutine_call
        module subroutine lower_method_call_i32(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_method_call_i32
        module subroutine lower_method_call_value(arena, &
                                                  node, &
                                                  context, &
                                                  value_kind, &
                                                  value, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_method_call_value
        module subroutine lower_derived_component_element_load(arena, &
                                                               node, &
                                                               context, &
                                                               value, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_component_element_load
        module subroutine lower_derived_component_assignment(arena, &
                                                             node, &
                                                             target, &
                                                             context, &
                                                             value, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(component_access_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_component_assignment
        module subroutine try_load_array_component_element(arena, &
                                                           access_index, &
                                                           zero_based, &
                                                           context, &
                                                           value, &
                                                           handled, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: access_index, zero_based
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine try_load_array_component_element
        module subroutine lower_allocate_scalar_component(arena, &
                                                          target_index, &
                                                          context, &
                                                          handled, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: target_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocate_scalar_component
        module subroutine lower_allocate_array_component(arena, &
                                                         target_index, &
                                                         context, &
                                                         handled, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: target_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_allocate_array_component
        module subroutine lower_alloc_array_component_section_assignment(arena, &
                                                                         node, &
                                                                         target, &
                                                                         context, &
                                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(array_slice_node), intent(in) :: target
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_alloc_array_component_section_assignment
        logical module function component_assign_rhs_is_scalar(arena, &
                                                               value_index, &
                                                               context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(inout) :: context
        end function component_assign_rhs_is_scalar
        module subroutine lower_component_rhs_value(arena, &
                                                    value_index, &
                                                    comp_kind, &
                                                    context, &
                                                    value, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            integer, intent(in) :: comp_kind
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_component_rhs_value
        module subroutine lower_derived_component_load(arena, &
                                                       node, &
                                                       context, &
                                                       value, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_component_load
        logical module function component_access_is_allocatable(arena, &
                                                                node, &
                                                                context) result(is_alloc)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function component_access_is_allocatable
        logical module function component_access_is_polymorphic(arena, &
                                                                node, &
                                                                context) result(is_polymorphic)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
        end function component_access_is_polymorphic
        logical module function component_access_is_alloc_array(arena, &
                                                                node, &
                                                                context) result(is_alloc)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function component_access_is_alloc_array
        logical module function component_access_is_alloc_char(arena, &
                                                               node, &
                                                               context) result(is_alloc_char)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function component_access_is_alloc_char
        logical module function component_access_is_indirect(arena, &
                                                             node, &
                                                             context) result(is_indirect)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function component_access_is_indirect
        logical module function is_derived_result_call(arena, value_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(in) :: context
        end function is_derived_result_call
        logical module function is_array_result_call(arena, value_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(in) :: context
        end function is_array_result_call
        module subroutine lower_array_result_call(arena, &
                                                  value_index, &
                                                  dest_symbol_index, &
                                                  context, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            integer, intent(in) :: dest_symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_array_result_call
        module subroutine lower_derived_result_call(arena, &
                                                    value_index, &
                                                    dest_symbol_index, &
                                                    context, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            integer, intent(in) :: dest_symbol_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_result_call
        module subroutine lower_derived_operator_assignment(arena, &
                                                            value_index, &
                                                            dest_symbol_index, &
                                                            context, &
                                                            handled, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            integer, intent(in) :: dest_symbol_index
            type(lowering_context_t), intent(inout) :: context
            logical, intent(out) :: handled
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_operator_assignment
        integer module function alloc_derived_inner_bytes(context, &
                                                          type_index, &
                                                          comp_index) result(bytes)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function alloc_derived_inner_bytes
        recursive logical module function access_chain_has_heap_hop(arena, &
                                                                    node_index, &
                                                                    context) result(hop)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function access_chain_has_heap_hop
        recursive module subroutine derived_instance_addr(arena, &
                                                          node_index, &
                                                          context, &
                                                          addr, &
                                                          type_index, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: addr
            integer, intent(out) :: type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine derived_instance_addr
        module subroutine lower_derived_component_address(arena, &
                                                          node, &
                                                          context, &
                                                          component_address, &
                                                          error_msg, &
                                                          feature)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: component_address
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in) :: feature
        end subroutine lower_derived_component_address
        integer module function derived_component_access_kind(arena, &
                                                              node, &
                                                              context) result(kind)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function derived_component_access_kind
        integer module function derived_component_char_length(context, &
                                                              type_index, &
                                                              comp_index) result(n)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
        end function derived_component_char_length
        module subroutine char_component_operands(arena, &
                                                  node, &
                                                  context, &
                                                  data_ptr, &
                                                  length, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(component_access_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: data_ptr
            type(lr_operand_desc_t), intent(out) :: length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine char_component_operands
        module subroutine store_char_component_value(arena, &
                                                     value_index, &
                                                     addr, &
                                                     dest_len, &
                                                     context, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lr_operand_desc_t), intent(in) :: addr
            integer, intent(in) :: dest_len
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_char_component_value
        recursive module function component_base_type_index(arena, &
                                                            base_index, &
                                                            context) result(type_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: base_index
            type(lowering_context_t), intent(in) :: context
            integer :: type_index
        end function component_base_type_index
        module subroutine emit_typed_component_store(context, &
                                                     comp_kind, &
                                                     value, &
                                                     addr, &
                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: comp_kind
            type(lr_operand_desc_t), intent(in) :: value
            type(lr_operand_desc_t), intent(in) :: addr
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_typed_component_store
    end interface
    interface
        module subroutine collect_program_parameters(arena, &
                                                     root_index, &
                                                     context, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_program_parameters
        logical module function declaration_is_old_style_parameter(node) result(is_old)
            type(declaration_node), intent(in) :: node
        end function declaration_is_old_style_parameter
        integer module function implicit_parameter_value_kind(name) result(value_kind)
            character(len=*), intent(in) :: name
        end function implicit_parameter_value_kind
        module subroutine collect_derived_type_definitions(arena, &
                                                           root_index, &
                                                           context, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_derived_type_definitions
        module subroutine reserve_derived_type_names(arena, indices, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: indices(:)
            type(lowering_context_t), intent(inout) :: context
        end subroutine reserve_derived_type_names
        module subroutine emit_type_info_constant(context, type_index, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_type_info_constant
        module subroutine collect_module_exports(arena, root_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_module_exports
        logical module function module_symbol_is_private(arena, mod_node, name)
            type(ast_arena_t), intent(in) :: arena
            type(module_node), intent(in) :: mod_node
            character(len=*), intent(in) :: name
        end function module_symbol_is_private
        logical module function decl_names_match(decl, name)
            type(declaration_node), intent(in) :: decl
            character(len=*), intent(in) :: name
        end function decl_names_match
        integer module function find_module_export_index(context, module_name) result(idx)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: module_name
        end function find_module_export_index
        logical module function symbol_is_scope_finalizable(context, &
                                                            symbol_index) result(is_finalizable)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
        end function symbol_is_scope_finalizable
        module subroutine emit_scalar_finalizer_call(context, symbol_index, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_scalar_finalizer_call
        module subroutine emit_array_finalizer_call(context, symbol_index, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_array_finalizer_call
        module subroutine emit_scope_exit_finalizers(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine emit_scope_exit_finalizers
        module subroutine lower_derived_type_definition(node, context, error_msg)
            type(derived_type_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_derived_type_definition
        recursive module subroutine register_derived_type_layout(node, &
                                                                 context, &
                                                                 layout_name, &
                                                                 error_msg, &
                                                                 parent_layout_name)
            type(derived_type_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: layout_name
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: parent_layout_name
        end subroutine register_derived_type_layout
        module subroutine character_default_words(context, &
                                                  type_index, &
                                                  comp_index, &
                                                  words, &
                                                  error_msg)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
            integer(c_int64_t), allocatable, intent(out) :: words(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine character_default_words
        module subroutine array_default_words(context, type_index, &
                                              comp_index, words, error_msg)
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: type_index
            integer, intent(in) :: comp_index
            integer(c_int64_t), allocatable, intent(out) :: words(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine array_default_words
        module subroutine collect_component_declaration(component_index, &
                                                        parent_line, &
                                                        parent_column, &
                                                        context, &
                                                        type_index, &
                                                        error_msg)
            integer, intent(in) :: component_index
            integer, intent(in) :: parent_line
            integer, intent(in) :: parent_column
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: type_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_component_declaration
        logical module function nested_default_constructor_initializer(component, &
                                                                       context, &
                                                                       nested_type_index)
            type(declaration_node), intent(in) :: component
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: nested_type_index
        end function nested_default_constructor_initializer
        integer module function character_component_slots(character_length)
            integer, intent(in) :: character_length
        end function character_component_slots
        logical module function is_proc_pointer_component(component) result(is_proc)
            type(declaration_node), intent(in) :: component
        end function is_proc_pointer_component
        logical module function is_proc_component_attribute(text) result(is_attribute)
            character(len=*), intent(in) :: text
        end function is_proc_component_attribute
        logical module function component_is_scalar_allocatable(component) result(is_scalar)
            type(declaration_node), intent(in) :: component
        end function component_is_scalar_allocatable
        logical module function component_alloc_array_rank_one(component) result(is_rank_one)
            type(declaration_node), intent(in) :: component
        end function component_alloc_array_rank_one
        integer module function component_alloc_array_rank(component) result(rank)
            type(declaration_node), intent(in) :: component
        end function component_alloc_array_rank
        logical module function component_alloc_array_rank_bounded(component) result(is_bounded)
            type(declaration_node), intent(in) :: component
        end function component_alloc_array_rank_bounded
        module subroutine add_derived_component(context, &
                                                type_index, &
                                                name, &
                                                line, &
                                                column, &
                                                has_default, &
                                                default_value, &
                                                array_size, &
                                                value_kind, &
                                                error_msg, &
                                                comp_type_index, &
                                                is_allocatable, &
                                                comp_char_length, &
                                                is_alloc_array, &
                                                alloc_rank, &
                                                comp_dim1, &
                                                is_pointer, &
                                                is_polymorphic, &
                                                default_index)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: type_index
            character(len=*), intent(in) :: name
            integer, intent(in) :: line, column
            logical, intent(in) :: has_default
            integer(c_int64_t), intent(in) :: default_value
            integer, intent(in) :: array_size
            integer, intent(in) :: value_kind
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: comp_type_index
            logical, intent(in), optional :: is_allocatable
            integer, intent(in), optional :: comp_char_length
            logical, intent(in), optional :: is_alloc_array
            integer, intent(in), optional :: alloc_rank
            integer, intent(in), optional :: comp_dim1
            logical, intent(in), optional :: is_pointer
            logical, intent(in), optional :: is_polymorphic
            integer, intent(in), optional :: default_index
        end subroutine add_derived_component
        module subroutine check_derived_type_definition_forms(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_derived_type_definition_forms
        logical module function is_type_body_keyword(packed) result(is_keyword)
            character(len=*), intent(in) :: packed
        end function is_type_body_keyword
        logical module function has_default_initializer(code) result(has_init)
            character(len=*), intent(in) :: code
        end function has_default_initializer
        module function remove_blanks(text) result(packed)
            character(len=*), intent(in) :: text
            character(len=:), allocatable :: packed
        end function remove_blanks
    end interface
    interface
        logical module function is_present_call(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_present_call
        module subroutine lower_present_condition(arena, &
                                                  node_index, &
                                                  context, &
                                                  value, &
                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_present_condition
        recursive module subroutine lower_logical_expression(arena, &
                                                             node_index, &
                                                             context, &
                                                             value, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_logical_expression
        module subroutine lower_logical_call(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_logical_call
        recursive module subroutine lower_f32_operand(arena, &
                                                      node_index, &
                                                      context, &
                                                      value, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_operand
        recursive module subroutine lower_f64_operand(arena, &
                                                      node_index, &
                                                      context, &
                                                      value, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_operand
        recursive module function is_integer_operand(arena, &
                                                     node_index, &
                                                     context) result(is_int)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            logical :: is_int
        end function is_integer_operand
        recursive integer module function integer_operand_kind(arena, &
                                                               node_index, &
                                                               context) result(kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function integer_operand_kind
        recursive module subroutine lower_integer_operand(arena, node_index, &
                                                          integer_kind, context, &
                                                          value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index, integer_kind
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_integer_operand
        integer module function wider_integer_kind(left_kind, right_kind) result(kind)
            integer, intent(in) :: left_kind, right_kind
        end function wider_integer_kind
        logical module function is_integer_component_access(arena, &
                                                            node_index, &
                                                            context) result(is_int)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_integer_component_access
        recursive module subroutine lower_f32_expression(arena, &
                                                         node_index, &
                                                         context, &
                                                         value, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_expression
        recursive module subroutine lower_f64_expression(arena, &
                                                         node_index, &
                                                         context, &
                                                         value, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_expression
        module subroutine defined_operation_operands(arena, node_index, op, &
                                                     left_index, right_index, &
                                                     line, column, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: op
            integer, intent(out) :: left_index, right_index, line, column
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine defined_operation_operands
        recursive logical module function overloaded_operator_slot(arena, &
                                                                   node_index, &
                                                                   context, slot)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: slot
        end function overloaded_operator_slot
        recursive integer module function operand_overload_kind(arena, &
                                                                node_index, &
                                                                context) &
                result(kind)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function operand_overload_kind
        module subroutine lower_overloaded_operator(arena, &
                                                    node_index, &
                                                    slot, &
                                                    context, &
                                                    value, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index, slot
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_overloaded_operator
        recursive logical module function operand_has_value_kind(arena, &
                                                                 node_index, &
                                                                 context, &
                                                                 want_kind) result(matches)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: want_kind
        end function operand_has_value_kind
        logical module function is_i64_binary_op(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_i64_binary_op
        logical module function is_i64_intrinsic_call(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_i64_intrinsic_call
        recursive module subroutine lower_i64_expression(arena, &
                                                         node_index, &
                                                         context, &
                                                         value, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i64_expression
        module subroutine lower_i64_array_element(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i64_array_element
        logical module function is_i8_binary_op(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_i8_binary_op
        logical module function is_i16_binary_op(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_i16_binary_op
        recursive module subroutine lower_i8_expression(arena, &
                                                        node_index, &
                                                        context, &
                                                        value, &
                                                        error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i8_expression
        module subroutine lower_i8_array_element(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i8_array_element
        recursive module subroutine lower_i16_expression(arena, &
                                                         node_index, &
                                                         context, &
                                                         value, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i16_expression
        module subroutine lower_i16_array_element(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i16_array_element
    end interface
    interface
        module subroutine get_unit_body_indices(arena, &
                                                root_index, &
                                                body_indices, &
                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            integer, allocatable, intent(out) :: body_indices(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine get_unit_body_indices
        logical module function name_precedes_in_list(arena, &
                                                      body_indices, &
                                                      pos, &
                                                      name) result(precedes)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            integer, intent(in) :: pos
            character(len=*), intent(in) :: name
        end function name_precedes_in_list
        logical module function procedure_unit_name(arena, &
                                                    node_index, &
                                                    name) result(is_proc)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: name
        end function procedure_unit_name
        module subroutine collect_internal_function_names(arena, &
                                                          root_index, &
                                                          context, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_internal_function_names
        logical module function proc_node_has_executable_body(arena, &
                                                              node_index) result(has_body)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function proc_node_has_executable_body
        logical module function decl_names_result(decl, result_name) result(names)
            type(declaration_node), intent(in) :: decl
            character(len=*), intent(in) :: result_name
        end function decl_names_result
        module subroutine register_internal_subroutine_name(node, &
                                                            context, &
                                                            error_msg, &
                                                            node_index)
            type(subroutine_def_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: node_index
        end subroutine register_internal_subroutine_name
        module subroutine register_internal_function_by_index(arena, &
                                                              node_index, &
                                                              context, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_internal_function_by_index
        module subroutine register_internal_subroutine_by_index(arena, &
                                                                node_index, &
                                                                context, &
                                                                error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_internal_subroutine_by_index
        module subroutine register_procedure_alias(context, &
                                                   source_name, &
                                                   alias_name, &
                                                   error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: source_name
            character(len=*), intent(in) :: alias_name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_procedure_alias
        integer module function proc_param_count(context, name) result(count)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function proc_param_count
        module subroutine register_internal_function_name(node, &
                                                          context, &
                                                          error_msg, &
                                                          node_index)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: node_index
        end subroutine register_internal_function_name
        logical module function result_var_is_procedure_pointer(node, &
                                                                context) result(is_procedure_pointer)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function result_var_is_procedure_pointer
        module subroutine function_value_kind(node, &
                                              context, &
                                              value_kind, &
                                              derived_type_index, &
                                              error_msg, &
                                              reference_index, &
                                              keep_narrow_integer)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: value_kind
            integer, intent(out) :: derived_type_index
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: reference_index
            logical, intent(in), optional :: keep_narrow_integer
        end subroutine function_value_kind
        logical module function result_var_body_decl_is_f64(node, context) result(is_f64)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function result_var_body_decl_is_f64
        logical module function function_has_i64_parameter(node, context) result(has_i64)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function function_has_i64_parameter
        recursive logical module function body_node_has_i64_literal(arena, &
                                                                    node_index) result(has_lit)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function body_node_has_i64_literal
        logical module function result_var_is_fixed_array(node, context) result(is_fixed)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function result_var_is_fixed_array
        logical module function result_var_is_data_pointer(node, &
                                                           context, &
                                                           pointee_kind) result(is_data_pointer)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            integer, intent(out) :: pointee_kind
        end function result_var_is_data_pointer
        logical module function declaration_is_fixed_rank1(decl) result(is_fixed)
            type(declaration_node), intent(in) :: decl
        end function declaration_is_fixed_rank1
        logical module function declaration_is_fixed_array(decl) result(is_fixed)
            type(declaration_node), intent(in) :: decl
        end function declaration_is_fixed_array
        logical module function result_var_is_alloc_array(node, context) result(is_alloc)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function result_var_is_alloc_array
        module subroutine alloc_array_result_info(node, &
                                                  context, &
                                                  is_alloc, &
                                                  elem_kind, &
                                                  rank)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
            logical, intent(out) :: is_alloc
            integer, intent(out) :: elem_kind
            integer, intent(out) :: rank
        end subroutine alloc_array_result_info
        integer module function result_var_derived_type(node, context) result(type_index)
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function result_var_derived_type
        module subroutine copy_internal_function_names(source, destination)
            type(lowering_context_t), intent(in) :: source
            type(lowering_context_t), intent(inout) :: destination
        end subroutine copy_internal_function_names
        module subroutine copy_derived_type_table(source, destination)
            type(lowering_context_t), intent(in) :: source
            type(lowering_context_t), intent(inout) :: destination
        end subroutine copy_derived_type_table
        module subroutine copy_module_exports(source, destination)
            type(lowering_context_t), intent(in) :: source
            type(lowering_context_t), intent(inout) :: destination
        end subroutine copy_module_exports
        module subroutine copy_declaration_registry(source, destination)
            type(lowering_context_t), intent(in) :: source
            type(lowering_context_t), intent(inout) :: destination
        end subroutine copy_declaration_registry
        module subroutine copy_host_global_symbols(source, destination)
            type(lowering_context_t), intent(in) :: source
            type(lowering_context_t), intent(inout) :: destination
        end subroutine copy_host_global_symbols
        module subroutine collect_host_associated_symbols(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine collect_host_associated_symbols
        logical module function host_array_scope_is_static(arena, &
                scope_node_index, has_initializer) result(is_static)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: scope_node_index
            logical, intent(in) :: has_initializer
        end function host_array_scope_is_static
        module subroutine materialize_host_character_globals(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_host_character_globals
        module subroutine materialize_host_dummy_slots(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_host_dummy_slots
        module subroutine publish_host_dummy_addresses(context, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine publish_host_dummy_addresses
        module subroutine load_function_result_value(context, &
                                                     symbol_index, &
                                                     value, &
                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine load_function_result_value
        logical module function symbol_has_global_storage(symbol)
            type(symbol_t), intent(in) :: symbol
        end function symbol_has_global_storage
        logical module function is_contained_i32_function(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_contained_i32_function
        logical module function is_contained_f32_function(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_contained_f32_function
        logical module function is_contained_f64_function(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_contained_f64_function
        logical module function is_contained_logical_function(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_contained_logical_function
        logical module function is_contained_derived_function(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_contained_derived_function
        logical module function is_contained_array_function(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_contained_array_function
        module subroutine contained_elemental_signature(arena, &
                                                        name, &
                                                        found, &
                                                        param_count, &
                                                        is_elemental, &
                                                        all_intent_in, &
                                                        bad_dummy)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            logical, intent(out) :: found
            integer, intent(out) :: param_count
            logical, intent(out) :: is_elemental
            logical, intent(out) :: all_intent_in
            character(len=:), allocatable, intent(out) :: bad_dummy
        end subroutine contained_elemental_signature
        logical module function is_contained_elemental_array_call(arena, &
                                                                  node_index, &
                                                                  context) result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_contained_elemental_array_call
        logical module function dummy_is_intent_in(arena, &
                                                   body_indices, &
                                                   dummy_name) result(is_in)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: body_indices(:)
            character(len=*), intent(in) :: dummy_name
        end function dummy_is_intent_in
        module subroutine contained_array_result_info(arena, &
                                                      context, &
                                                      name, &
                                                      element_kind, &
                                                      array_size, &
                                                      error_msg, &
                                                      character_length)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
            integer, intent(out) :: element_kind
            integer, intent(out) :: array_size
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(out), optional :: character_length
        end subroutine contained_array_result_info
        integer module function contained_function_kind(context, name) result(value_kind)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function contained_function_kind
        logical module function is_contained_function_reference(node, &
                                                                context) result(is_ref)
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_contained_function_reference
        logical module function is_contained_deferred_char_function(context, name)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function is_contained_deferred_char_function
        module subroutine lower_internal_functions(arena, root_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_internal_functions
        module subroutine lower_module_procedures(arena, root_index, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_module_procedures
        module subroutine lower_one_module_procedure(arena, &
                                                     node_index, &
                                                     module_name, &
                                                     context, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: module_name
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_one_module_procedure
        module subroutine lower_nested_internal_procedures(arena, &
                                                           body_indices, &
                                                           context, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_nested_internal_procedures
        logical module function procedure_has_nested_contains(arena, body_indices)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
        end function procedure_has_nested_contains
        module subroutine register_procedures_from_indices(arena, &
                                                           declaration_indices, &
                                                           procedure_indices, &
                                                           context, &
                                                           error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: declaration_indices(:)
            integer, allocatable, intent(in) :: procedure_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_procedures_from_indices
        module subroutine register_nested_internal_names(arena, &
                                                         body_indices, &
                                                         context, &
                                                         error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, allocatable, intent(in) :: body_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine register_nested_internal_names
        logical module function is_internal_procedure_entry(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function is_internal_procedure_entry
        module subroutine lower_scalar_function(arena, &
                                                node, &
                                                parent_context, &
                                                error_msg, &
                                                emit_name_override, &
                                                procedure_node_index)
            type(ast_arena_t), intent(in) :: arena
            type(function_def_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: parent_context
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: emit_name_override
            integer, intent(in), optional :: procedure_node_index
        end subroutine lower_scalar_function
    end interface
    interface
        integer(c_int64_t) module function selected_int_kind_value(r) result(kind_value)
            integer(c_int64_t), intent(in) :: r
        end function selected_int_kind_value
        integer(c_int64_t) module function selected_real_kind_value(p, &
                                                                    r) result(kind_value)
            integer(c_int64_t), intent(in) :: p, r
        end function selected_real_kind_value
        recursive module subroutine lower_f32_intrinsic_arg(arena, &
                                                            node_index, &
                                                            context, &
                                                            value, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_intrinsic_arg
        recursive module subroutine lower_f64_intrinsic_arg(arena, &
                                                            node_index, &
                                                            context, &
                                                            value, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_intrinsic_arg
        integer module function reduction_operation(name) result(op)
            character(len=*), intent(in) :: name
        end function reduction_operation
        logical module function reduction_is_mask_valued(op) result(is_mask)
            integer, intent(in) :: op
        end function reduction_is_mask_valued
        module subroutine select_value(context, &
                                       condition, &
                                       true_value, &
                                       false_value, &
                                       value, &
                                       error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: condition
            type(lr_operand_desc_t), intent(in) :: true_value
            type(lr_operand_desc_t), intent(in) :: false_value
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine select_value
        logical module function require_intrinsic_arg_count(node, &
                                                            min_count, &
                                                            max_count, &
                                                            error_msg)
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: min_count
            integer, intent(in) :: max_count
            character(len=:), allocatable, intent(out) :: error_msg
        end function require_intrinsic_arg_count
        integer module function i32_intrinsic_id(name) result(intrinsic_id)
            character(len=*), intent(in) :: name
        end function i32_intrinsic_id
        integer module function f64_intrinsic_id(name) result(intrinsic_id)
            character(len=*), intent(in) :: name
        end function f64_intrinsic_id
        module subroutine unsupported_intrinsic_error(node, error_msg)
            type(call_or_subscript_node), intent(in) :: node
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine unsupported_intrinsic_error
        module subroutine lower_command_argument_count(node, context, value, error_msg)
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_command_argument_count
        module subroutine lower_get_command_argument(arena, &
                                                     arg_indices, &
                                                     context, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: arg_indices(:)
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_get_command_argument
        module subroutine lower_real_inquiry_intrinsic(arena, &
                                                       node, &
                                                       context, &
                                                       vk, &
                                                       value, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_real_inquiry_intrinsic
        module subroutine lower_ieee_value_intrinsic(arena, &
                                                     node, &
                                                     context, &
                                                     value_kind, &
                                                     value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: value_kind
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_ieee_value_intrinsic
        logical module function is_ieee_logical_inquiry(name) result(is_inquiry)
            character(len=*), intent(in) :: name
        end function is_ieee_logical_inquiry
        module subroutine lower_ieee_logical_inquiry(arena, node, context, value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_ieee_logical_inquiry
        module subroutine lower_ieee_is_nan_intrinsic(arena, &
                                                      node, &
                                                      context, &
                                                      value, &
                                                      error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_ieee_is_nan_intrinsic
        module subroutine lower_f32_minmax_intrinsic(arena, &
                                                     node, &
                                                     predicate, &
                                                     context, &
                                                     value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer(c_int), intent(in) :: predicate
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_minmax_intrinsic
        recursive module subroutine lower_legacy_integer_conversion(arena, &
                                                                    node, &
                                                                    context, &
                                                                    want_f64, &
                                                                    value, &
                                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: want_f64
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_legacy_integer_conversion
        recursive module subroutine lower_legacy_double_narrowing(arena, &
                                                                  node, &
                                                                  context, &
                                                                  value, &
                                                                  error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_legacy_double_narrowing
        module subroutine lower_i64_from_f64_intrinsic(arena, &
                                                       node, &
                                                       libm_name, &
                                                       context, &
                                                       value, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            character(len=*), intent(in) :: libm_name
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i64_from_f64_intrinsic
        recursive module subroutine lower_f64_abs_intrinsic(arena, &
                                                            node, &
                                                            context, &
                                                            value, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_abs_intrinsic
        module subroutine lower_btest_intrinsic(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_btest_intrinsic
        module subroutine lower_f64_minmax_intrinsic(arena, &
                                                     node, &
                                                     predicate, &
                                                     context, &
                                                     value, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer(c_int), intent(in) :: predicate
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_minmax_intrinsic
        module subroutine lower_f64_real_intrinsic(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_real_intrinsic
        module subroutine reduction_identity(context, op, vk, acc, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: op
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(out) :: acc
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reduction_identity
        module subroutine reduction_combine(context, op, vk, acc, elem, error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: op
            integer, intent(in) :: vk
            type(lr_operand_desc_t), intent(inout) :: acc
            type(lr_operand_desc_t), intent(in) :: elem
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reduction_combine
        module subroutine lower_i32_dot_product_intrinsic(arena, &
                                                          node, &
                                                          context, &
                                                          value, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_dot_product_intrinsic
        module subroutine lower_logical_dot_product_intrinsic(arena, &
                                                              node, &
                                                              context, &
                                                              value, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_logical_dot_product_intrinsic
        module subroutine lower_f32_dot_product_intrinsic(arena, &
                                                          node, &
                                                          context, &
                                                          value, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_dot_product_intrinsic
        module subroutine lower_f64_dot_product_intrinsic(arena, &
                                                          node, &
                                                          context, &
                                                          value, &
                                                          error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_dot_product_intrinsic
        module subroutine lower_int_intrinsic_call(arena, node, intrinsic_id, &
                                                   ikind, context, value, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: intrinsic_id
            integer, intent(in) :: ikind
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_int_intrinsic_call
        module subroutine lower_f32_intrinsic_call(arena, &
                                                   node, &
                                                   intrinsic_id, &
                                                   context, &
                                                   value, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: intrinsic_id
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f32_intrinsic_call
        recursive module subroutine lower_f64_intrinsic_call(arena, &
                                                             node, &
                                                             intrinsic_id, &
                                                             context, &
                                                             value, &
                                                             error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            integer, intent(in) :: intrinsic_id
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_f64_intrinsic_call
        module subroutine lower_i32_legacy_minmax_call(arena, &
                                                       node, &
                                                       context, &
                                                       real_args, &
                                                       is_max, &
                                                       value, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            logical, intent(in) :: real_args
            logical, intent(in) :: is_max
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_legacy_minmax_call
    end interface
    interface
        module subroutine record_namelist_group(node, context, error_msg)
            type(namelist_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine record_namelist_group
        integer module function find_namelist_group(context, name) result(idx)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function find_namelist_group
        logical module function is_namelist_read(node, context) result(is_nml)
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_namelist_read
        logical module function is_namelist_write(node, context) result(is_nml)
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(in) :: context
        end function is_namelist_write
        module subroutine lower_namelist_write(node, context, error_msg)
            type(write_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_namelist_write
        module subroutine lower_namelist_read(node, context, error_msg)
            type(read_statement_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_namelist_read
        module subroutine check_namelist_members(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_namelist_members
        module subroutine namelist_next_statement(source, &
                                                  pos, &
                                                  line_no, &
                                                  stmt, &
                                                  stmt_line, &
                                                  found)
            character(len=*), intent(in) :: source
            integer, intent(inout) :: pos
            integer, intent(inout) :: line_no
            character(len=:), allocatable, intent(out) :: stmt
            integer, intent(out) :: stmt_line
            logical, intent(out) :: found
        end subroutine namelist_next_statement
        logical module function is_namelist_statement_text(text) result(is_nml)
            character(len=*), intent(in) :: text
        end function is_namelist_statement_text
        module subroutine namelist_take_group(stmt, n, p, group, ok)
            character(len=*), intent(in) :: stmt
            integer, intent(in) :: n
            integer, intent(inout) :: p
            character(len=:), allocatable, intent(out) :: group
            logical, intent(out) :: ok
        end subroutine namelist_take_group
        module subroutine namelist_take_member(stmt, n, p, member, new_group, ok)
            character(len=*), intent(in) :: stmt
            integer, intent(in) :: n
            integer, intent(inout) :: p
            character(len=:), allocatable, intent(out) :: member
            logical, intent(out) :: new_group
            logical, intent(out) :: ok
        end subroutine namelist_take_member
        integer module function namelist_find_declaration(arena, &
                                                          name, &
                                                          max_line) result(decl_index)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(in) :: max_line
        end function namelist_find_declaration
        logical module function namelist_decl_declares(decl, name) result(declares)
            type(declaration_node), intent(in) :: decl
            character(len=*), intent(in) :: name
        end function namelist_decl_declares
        logical module function namelist_name_is_procedure(arena, name) result(is_proc)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function namelist_name_is_procedure
        logical module function namelist_declaration_is_private(arena, &
                                                                decl_index, &
                                                                name) result(is_private)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: decl_index
            character(len=*), intent(in) :: name
        end function namelist_declaration_is_private
        integer module function namelist_owner_module(arena, node_index) result(owner)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function namelist_owner_module
        logical module function namelist_member_has_private_components(arena, &
                                                                       source, &
                                                                       decl_index, &
                                                                       stmt_line) result(bad)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: source
            integer, intent(in) :: decl_index
            integer, intent(in) :: stmt_line
        end function namelist_member_has_private_components
        recursive logical module function namelist_source_type_private(source, &
                                                                       name, &
                                                                       here, &
                                                                       depth) result(bad)
            character(len=*), intent(in) :: source
            character(len=*), intent(in) :: name
            character(len=*), intent(in) :: here
            integer, intent(in) :: depth
        end function namelist_source_type_private
        module function namelist_derived_base_name(type_name) result(base)
            character(len=*), intent(in) :: type_name
            character(len=:), allocatable :: base
        end function namelist_derived_base_name
        recursive logical module function namelist_type_private_components(arena, &
                                                                           name, &
                                                                           mod_index, &
                                                                           depth) result(bad)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
            integer, intent(in) :: mod_index
            integer, intent(in) :: depth
        end function namelist_type_private_components
        logical module function namelist_components_private(arena, components) result(bad)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: components(:)
        end function namelist_components_private
        recursive logical module function namelist_components_private_nested(arena, &
                                                                             components, &
                                                                             mod_index, &
                                                                             depth) result(bad)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: components(:)
            integer, intent(in) :: mod_index
            integer, intent(in) :: depth
        end function namelist_components_private_nested
        integer module function namelist_find_derived_type(arena, name) result(idx)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: name
        end function namelist_find_derived_type
    end interface
    interface
        logical module function derived_type_is_parameterized(node) result(is_pdt)
            type(derived_type_node), intent(in) :: node
        end function derived_type_is_parameterized
        module subroutine record_pdt_template(context, name)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
        end subroutine record_pdt_template
        integer module function find_pdt_template(context, name) result(slot)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: name
        end function find_pdt_template
        integer module function pdt_template_node_index(arena, base) result(node_index)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: base
        end function pdt_template_node_index
        module subroutine pdt_declaration_instance(arena, &
                                                   context, &
                                                   node, &
                                                   instance_name, &
                                                   found, &
                                                   error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            type(declaration_node), intent(in) :: node
            character(len=:), allocatable, intent(out) :: instance_name
            logical, intent(out) :: found
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine pdt_declaration_instance
        module subroutine instantiate_pdt_declarations(arena, context, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine instantiate_pdt_declarations
    end interface

    interface
        module subroutine define_declared_character_symbol(context, node, name, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(declaration_node), intent(in) :: node
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_declared_character_symbol
        logical module function character_length_is_len_trim(node)
            type(declaration_node), intent(in) :: node
        end function character_length_is_len_trim
        module subroutine declaration_character_length(context, &
                                                       node, &
                                                       character_length, &
                                                       error_msg, &
                                                       reference_index)
            type(lowering_context_t), intent(in) :: context
            type(declaration_node), intent(in) :: node
            integer, intent(out) :: character_length
            character(len=:), allocatable, intent(out) :: error_msg
            integer, intent(in), optional :: reference_index
        end subroutine declaration_character_length
        logical module function result_length_is_local_variable(context, node)
            type(lowering_context_t), intent(in) :: context
            type(declaration_node), intent(in) :: node
        end function result_length_is_local_variable
        logical module function runtime_character_length(context, node)
            type(lowering_context_t), intent(in) :: context
            type(declaration_node), intent(in) :: node
        end function runtime_character_length
        logical module function length_expr_references_runtime_symbol(context, expr)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: expr
        end function length_expr_references_runtime_symbol
        logical module function token_is_runtime_symbol(context, token)
            type(lowering_context_t), intent(in) :: context
            character(len=*), intent(in) :: token
        end function token_is_runtime_symbol
        module subroutine define_character_symbol(context, &
                                                  name, &
                                                  character_length, &
                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            integer, intent(in) :: character_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_character_symbol
        module subroutine lower_character_assignment(arena, &
                                                     node, &
                                                     context, &
                                                     symbol_index, &
                                                     error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_assignment
        recursive module subroutine concat_character_literals(arena, &
                                                              node_index, &
                                                              accumulated, &
                                                              ok)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=:), allocatable, intent(out) :: accumulated
            logical, intent(out) :: ok
        end subroutine concat_character_literals
        module subroutine normalize_character_literal(literal_text, character_length)
            character(len=:), allocatable, intent(inout) :: literal_text
            integer, intent(in) :: character_length
        end subroutine normalize_character_literal
        logical module function is_character_type_name(name)
            character(len=*), intent(in) :: name
        end function is_character_type_name
        module subroutine parse_character_length(type_name, character_length, error_msg)
            character(len=*), intent(in) :: type_name
            integer, intent(out) :: character_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine parse_character_length
        module subroutine define_deferred_character_symbol(context, name, error_msg)
            type(lowering_context_t), intent(inout) :: context
            character(len=*), intent(in) :: name
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine define_deferred_character_symbol
        module subroutine upgrade_existing_deferred_character_symbol(context, &
                                                                     index, &
                                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine upgrade_existing_deferred_character_symbol
        module subroutine set_character_storage(context, &
                                                symbol_index, &
                                                capacity, &
                                                storage_class, &
                                                error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(in) :: capacity
            integer(c_int64_t), intent(in) :: storage_class
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine set_character_storage
        module subroutine release_owned_character_storage(context, &
                                                          symbol_index, &
                                                          error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine release_owned_character_storage
        module subroutine initialize_fixed_character_result(context, &
                                                            symbol_index, &
                                                            error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine initialize_fixed_character_result
        module subroutine bind_character_parameter_symbol(context, &
                                                          symbol_index, &
                                                          error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_character_parameter_symbol
        module subroutine bind_fixed_character_parameter_symbol(context, &
                                                                symbol_index, &
                                                                character_length, &
                                                                error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: character_length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine bind_fixed_character_parameter_symbol
        module subroutine char_length_operands(context, &
                                               symbol_index, &
                                               data_ptr, &
                                               length, &
                                               error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            type(lr_operand_desc_t), intent(out) :: data_ptr
            type(lr_operand_desc_t), intent(out) :: length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine char_length_operands
        logical module function is_character_merge_call(arena, &
                                                        node_index, &
                                                        context) result(is_merge)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_character_merge_call
        module subroutine store_fixed_character_value(context, &
                                                      dest_symbol_index, &
                                                      src_data, &
                                                      src_len, &
                                                      error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            type(lr_operand_desc_t), intent(in) :: src_data
            type(lr_operand_desc_t), intent(in) :: src_len
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine store_fixed_character_value
        module subroutine lower_runtime_fixed_char_assignment(arena, &
                                                              value_index, &
                                                              context, &
                                                              dest_symbol_index, &
                                                              error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: value_index
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: dest_symbol_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_runtime_fixed_char_assignment
        module subroutine lower_i32_len_intrinsic(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_i32_len_intrinsic
        logical module function is_trim_call(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_trim_call
        module subroutine character_array_symbol_element_operands(context, &
                                                                  symbol_index, &
                                                                  linear_index, &
                                                                  data_ptr, &
                                                                  length, &
                                                                  error_msg)
            type(lowering_context_t), intent(inout) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: linear_index
            type(lr_operand_desc_t), intent(out) :: data_ptr
            type(lr_operand_desc_t), intent(out) :: length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine character_array_symbol_element_operands
        recursive module subroutine char_expr_operands(arena, &
                                                       node_index, &
                                                       context, &
                                                       data_ptr, &
                                                       length, &
                                                       error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: data_ptr
            type(lr_operand_desc_t), intent(out) :: length
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine char_expr_operands
        module subroutine reject_constant_substring_overrun(arena, &
                                                            context, &
                                                            symbol_index, &
                                                            lower_index, &
                                                            upper_index, &
                                                            error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            integer, intent(in) :: symbol_index
            integer, intent(in) :: lower_index
            integer, intent(in) :: upper_index
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine reject_constant_substring_overrun
        module subroutine lower_character_substring_assignment(arena, &
                                                               node, &
                                                               context, &
                                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(assignment_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_substring_assignment
        module subroutine materialize_character_view(context, &
                                                     data_ptr, &
                                                     length, &
                                                     buf, &
                                                     error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: data_ptr
            type(lr_operand_desc_t), intent(in) :: length
            type(lr_operand_desc_t), intent(out) :: buf
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_character_view
        module subroutine materialize_character_print_view(context, data_ptr, &
                                                           length, buffer, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: data_ptr, length
            type(lr_operand_desc_t), intent(out) :: buffer
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine materialize_character_print_view
        logical module function is_character_array_element(arena, &
                                                           node_index, &
                                                           context) result(is_elem)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_character_array_element
        logical module function is_contained_char_result_call(arena, &
                                                              node_index, &
                                                              context) result(is_call)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_contained_char_result_call
        recursive logical module function is_character_concat_actual(arena, &
                                                                     node_index, &
                                                                     context) result(is_char)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_character_concat_actual
        recursive logical module function is_direct_character_operand(arena, &
                                                                      node_index, &
                                                                      context) result(is_char)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_direct_character_operand
        logical module function is_char_expr_call(arena, node_index, context)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_char_expr_call
        recursive logical module function is_character_concat(arena, &
                                                              node_index, &
                                                              context) result(is_concat)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_character_concat
        recursive logical module function is_character_operand(arena, &
                                                               node_index, &
                                                               context) result(is_char)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(in) :: context
        end function is_character_operand
        module subroutine lower_character_condition(arena, &
                                                    bin_op, &
                                                    left_idx, &
                                                    right_idx, &
                                                    context, &
                                                    value, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=*), intent(in) :: bin_op
            integer, intent(in) :: left_idx, right_idx
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_character_condition
        logical module function is_named_char_call(arena, node_index, name)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            character(len=*), intent(in) :: name
        end function is_named_char_call
        module subroutine lower_iachar_intrinsic(arena, node, context, value, error_msg)
            type(ast_arena_t), intent(in) :: arena
            type(call_or_subscript_node), intent(in) :: node
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_iachar_intrinsic
        module subroutine compute_leading_blanks(context, &
                                                 data_ptr, &
                                                 length, &
                                                 value, &
                                                 error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: data_ptr
            type(lr_operand_desc_t), intent(in) :: length
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine compute_leading_blanks
        module subroutine fill_spaces(context, buf, count, error_msg)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(in) :: buf
            type(lr_operand_desc_t), intent(in) :: count
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine fill_spaces
        module subroutine check_character_length_specs(arena, error_msg)
            type(ast_arena_t), intent(in) :: arena
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine check_character_length_specs
        integer module function next_character_keyword(lowered, from) result(at)
            character(len=*), intent(in) :: lowered
            integer, intent(in) :: from
        end function next_character_keyword
        logical module function identifier_boundary(lowered, start, word_len)
            character(len=*), intent(in) :: lowered
            integer, intent(in) :: start
            integer, intent(in) :: word_len
        end function identifier_boundary
        logical module function statement_is_implicit(lowered)
            character(len=*), intent(in) :: lowered
        end function statement_is_implicit
    end interface
    interface
        integer module function program_node_count(arena) result(count)
            type(ast_arena_t), intent(in) :: arena
        end function program_node_count
        logical module function body_index_is_procedure_def(arena, &
                                                            node_index) result(is_proc)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function body_index_is_procedure_def
        logical module function module_use_is_resolvable(arena, &
                                                         context, &
                                                         use_node) result(resolvable)
            type(ast_arena_t), intent(in) :: arena
            type(lowering_context_t), intent(in) :: context
            type(use_statement_node), intent(in) :: use_node
        end function module_use_is_resolvable
        logical module function emit_executable_output(session, &
                                                       output_path, &
                                                       link_objects, &
                                                       close_main, &
                                                       error_msg) result(ok)
            type(liric_session_t), intent(inout) :: session
            character(len=*), intent(in) :: output_path
            character(len=*), intent(in), optional :: link_objects(:)
            logical, intent(in) :: close_main
            character(len=:), allocatable, intent(out) :: error_msg
        end function emit_executable_output
        module subroutine link_objects_to_liric_exe(output_path, link_objects, &
                                                    error_msg)
            character(len=*), intent(in) :: output_path
            character(len=*), intent(in) :: link_objects(:)
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine link_objects_to_liric_exe
        logical module function module_declaration_is_parameter(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function module_declaration_is_parameter
        logical module function module_declaration_is_procedure(arena, node_index)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
        end function module_declaration_is_procedure
        logical module function unit_is_procedure_only(arena, &
                                                       root_index) result(procs_only)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
        end function unit_is_procedure_only
        logical module function unit_defines_main(arena, root_index) result(has_main)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
        end function unit_defines_main
        recursive module subroutine lower_statement(arena, &
                                                    node_index, &
                                                    context, &
                                                    value, &
                                                    error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_index
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_statement
        recursive module subroutine lower_statement_list(arena, &
                                               node_indices, &
                                               context, &
                                               value, &
                                               terminated, &
                                               error_msg)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: node_indices(:)
            type(lowering_context_t), intent(inout) :: context
            type(lr_operand_desc_t), intent(out) :: value
            logical, intent(out) :: terminated
            character(len=:), allocatable, intent(out) :: error_msg
        end subroutine lower_statement_list
        module subroutine lower_program_to_liric_exe(arena, &
                                                     root_index, &
                                                     output_path, &
                                                     error_msg, &
                                                     include_paths, &
                                                     link_objects, &
                                                     backend, &
                                                     opt_level, &
                                                     lazy_mode)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            character(len=*), intent(in) :: output_path
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: include_paths(:)
            character(len=*), intent(in), optional :: link_objects(:)
            integer, intent(in), optional :: backend
            integer, intent(in), optional :: opt_level
            logical, intent(in), optional :: lazy_mode
        end subroutine lower_program_to_liric_exe
        module subroutine lower_program_to_liric_object(arena, &
                                                        root_index, &
                                                        output_path, &
                                                        error_msg, &
                                                        include_paths, &
                                                        backend, &
                                                        opt_level, &
                                                        lazy_mode)
            type(ast_arena_t), intent(in) :: arena
            integer, intent(in) :: root_index
            character(len=*), intent(in) :: output_path
            character(len=:), allocatable, intent(out) :: error_msg
            character(len=*), intent(in), optional :: include_paths(:)
            integer, intent(in), optional :: backend
            integer, intent(in), optional :: opt_level
            logical, intent(in), optional :: lazy_mode
        end subroutine lower_program_to_liric_object
    end interface
contains
    subroutine lower_declaration(node_in, node_index, context, error_msg)
        !! Lower a declaration, then record the FortFront binding identity of
        !! every name it declares (#327). Registration happens after lowering
        !! so it sees the symbol slot the declaration actually produced,
        !! whichever of the many declaration paths below created it.
        type(declaration_node), intent(in) :: node_in
        ! Arena index of this declaration, the unique key for SAVE-local globals.
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: enclosing_declaration_index

        ! Publish this declaration as the scope anchor for the specification
        ! expressions it contains (#329). A declaration nests only through a
        ! derived-type definition, whose components lower on their own path,
        ! so saving and restoring the previous value is enough to keep a
        ! stale anchor from leaking into an unrelated declaration.
        enclosing_declaration_index = context%current_declaration_index
        context%current_declaration_index = node_index
        call lower_declaration_entities(node_in, node_index, context, error_msg)
        context%current_declaration_index = enclosing_declaration_index
        if (len_trim(error_msg) > 0) return
        call register_declaration_bindings(context, node_in, node_index)
    end subroutine lower_declaration

    subroutine register_declaration_bindings(context, node, node_index)
        !! Bind each name this declaration introduces to its lowering symbol
        !! by FortFront binding identity. Nothing is registered unless
        !! FortFront agrees that, at the declaration's own site, the name
        !! denotes this very declaration: ffc must never invent an identity.
        type(lowering_context_t), intent(inout) :: context
        type(declaration_node), intent(in) :: node
        integer, intent(in) :: node_index
        integer :: i

        if (node_index <= 0) return
        if (node%is_multi_declaration .and. allocated(node%var_names)) then
            do i = 1, size(node%var_names)
                call register_declaration_binding(context, &
                    trim(node%var_names(i)), node_index)
            end do
            return
        end if
        if (allocated(node%var_name)) &
            call register_declaration_binding(context, trim(node%var_name), &
            node_index)
    end subroutine register_declaration_bindings

    subroutine register_declaration_binding(context, name, node_index)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(in) :: node_index
        type(declaration_binding_t) :: binding
        character(len=:), allocatable :: resolve_error
        integer :: symbol_index, binding_index

        if (len_trim(name) == 0) return
        ! The declaration has just run, so the newest same-named slot is the
        ! one it produced. This is the last place text is used as a key.
        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) return
        call resolve_name_at_node(context%arena, node_index, name, binding, &
            resolve_error)
        if (len_trim(resolve_error) > 0) return
        if (.not. binding%found) return
        if (binding%declaration_node_index /= node_index) return
        if (binding%scope_node_index <= 0) return
        if (context%declaration_collection_complete) then
            if (find_declaration_record(context, binding) <= 0) return
        end if
        binding_index = find_symbol_for_binding(context, binding)
        if (binding_index > 0) then
            symbol_index = binding_index
        else if (context%symbols(symbol_index)%has_binding) then
            return
        end if
        call attach_symbol_binding(context, symbol_index, binding)
    end subroutine register_declaration_binding

    subroutine attach_symbol_binding(context, symbol_index, binding)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        type(declaration_binding_t), intent(in) :: binding

        if (symbol_index <= 0 .or. symbol_index > context%symbol_count) return
        if (.not. binding%found) return
        context%symbols(symbol_index)%has_binding = .true.
        context%symbols(symbol_index)%binding_declaration_index = &
            binding%declaration_node_index
        context%symbols(symbol_index)%binding_entity_index = &
            binding%declaration_entity_index
        context%symbols(symbol_index)%binding_scope_index = &
            binding%scope_node_index
        call context%binding_table%insert_binding( &
            binding%declaration_node_index, binding%declaration_entity_index, &
            binding%scope_node_index, symbol_index)
    end subroutine attach_symbol_binding

    subroutine push_storage_scope(context, saved_symbol_count, saved_floor)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(out) :: saved_symbol_count
        integer, intent(out) :: saved_floor

        saved_symbol_count = context%symbol_count
        saved_floor = context%block_scope_floor
        context%block_scope_floor = saved_symbol_count
        context%storage_scope_depth = context%storage_scope_depth + 1
    end subroutine push_storage_scope

    subroutine pop_storage_scope(context, saved_symbol_count, saved_floor)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: saved_symbol_count
        integer, intent(in) :: saved_floor

        call context%binding_table%drop_bindings_from(saved_symbol_count + 1)
        context%symbol_count = saved_symbol_count
        context%block_scope_floor = saved_floor
        context%storage_scope_depth = max(0, context%storage_scope_depth - 1)
    end subroutine pop_storage_scope

    subroutine lower_declaration_entities(node_in, node_index, context, error_msg)
        type(declaration_node), intent(in) :: node_in
        ! Arena index of this declaration, the unique key for SAVE-local globals.
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        ! A DIMENSION statement (is_array, no type) and the variable's typed
        ! declaration arrive as two separate nodes. Merge the pending shape into
        ! a local working copy so an otherwise-scalar typed declaration lowers as
        ! the intended array; skip the bare DIMENSION statement itself.
        type(declaration_node) :: node
        integer :: array_lower_bound
        integer :: array_size
        integer :: derived_type_index
        integer :: i
        integer :: value_kind
        integer :: pointer_symbol
        logical :: complex_dummy_pointer

        if (declaration_is_bare_dimension(node_in)) then
            call set_empty(error_msg)
            return
        end if
        ! A bare EXTERNAL statement (external :: bar) names a procedure, not a
        ! variable, and carries no type. The call site resolves the procedure
        ! from the function table, so the statement itself defines no storage.
        if (declaration_is_bare_external(node_in)) then
            call set_empty(error_msg)
            return
        end if
        node = node_in
        if (.not. node%is_array .and. allocated(node%var_name)) &
            call apply_pending_dimension(context, node)
        derived_type_index = declaration_derived_type_index(context, node)
        if (derived_type_index > 0) then
            call lower_derived_type_declaration(node, context, derived_type_index, &
                error_msg)
            return
        end if
        ! Procedure pointer: procedure(iface), pointer :: fp (#245 B3d).
        ! Detected by type_name starting with "procedure" and is_pointer.
        if (node%is_pointer .and. declaration_names_procedure(node_in)) then
            call lower_proc_pointer_declaration(node, context, error_msg)
            return
        end if
        ! A PROCEDURE declaration statement (procedure(iface) :: p) names an
        ! external procedure with an explicit interface, not storage. Calls
        ! resolve through the procedure table, so it defines no operand (#364).
        if (declaration_names_procedure(node_in)) then
            call set_empty(error_msg)
            return
        end if
        if ((node%is_pointer .or. node%is_target) .and. node%is_array) then
            ! TARGET is permitted on an assumed-shape dummy. It uses the same
            ! caller-supplied descriptor as an ordinary assumed-shape dummy;
            ! only the target property is retained for pointer association.
            if (node%is_target .and. declaration_is_assumed_shape(node, context)) then
                call declaration_value_kind(node, value_kind, error_msg, context, &
                    node_index)
                if (len_trim(error_msg) > 0) return
                call lower_assumed_shape_declaration(node, context, value_kind, &
                    error_msg)
                if (len_trim(error_msg) > 0) return
                call mark_declared_targets(node, context)
                return
            end if
            call declaration_value_kind(node, value_kind, error_msg, context, &
                node_index)
            if (len_trim(error_msg) > 0) return
            ! A character TARGET array has ordinary character array storage.
            if (value_kind == VALUE_CHARACTER .and. .not. node%is_pointer) then
                call lower_character_array_declaration(node, context, error_msg)
                if (len_trim(error_msg) > 0) return
                call mark_declared_targets(node, context)
                return
            end if
            call lower_pointer_target_array(node, context, value_kind, error_msg)
            return
        end if
        if (node%is_pointer .or. node%is_target) then
            call declaration_value_kind(node, value_kind, error_msg, context, &
                node_index)
            if (len_trim(error_msg) > 0) return
            complex_dummy_pointer = .false.
            if ((value_kind == VALUE_C4 .or. value_kind == VALUE_C8) .and. &
                allocated(node%var_name)) then
                pointer_symbol = find_symbol_compat(context, node%var_name)
                if (pointer_symbol > 0) then
                    complex_dummy_pointer = &
                        context%symbols(pointer_symbol)%is_dummy_argument
                end if
            end if
            if (value_kind /= VALUE_I32 .and. value_kind /= VALUE_F32 .and. &
                value_kind /= VALUE_F64 .and. value_kind /= VALUE_LOGICAL .and. &
                value_kind /= VALUE_CHARACTER .and. .not. complex_dummy_pointer) then
                call unsupported_feature_error('pointer/target declaration', &
                    node%line, node%column, &
                    'direct LIRIC session supports scalar integer, real, logical, '// &
                    'and fixed-length character pointer/target only (#452)', &
                    error_msg)
                return
            end if
            call lower_scalar_pointer_target(node, context, value_kind, error_msg)
            return
        end if
        if (node%is_array) then
            ! A saved array lives in one static global emitted by the pre-pass,
            ! so bind it there instead of allocating call-local storage (#466).
            if (node%is_save .and. .not. node%is_allocatable) then
                call lower_saved_array_declaration(context%arena, node, &
                                                   node_index, context, error_msg)
                return
            end if
            call declaration_value_kind(node, value_kind, error_msg, context, &
                node_index)
            if (len_trim(error_msg) > 0) return
            if (value_kind == VALUE_CHARACTER) then
                call lower_character_array_declaration(node, context, error_msg)
                return
            end if
            if (value_kind /= VALUE_I32 .and. value_kind /= VALUE_F32 .and. &
                value_kind /= VALUE_F64 .and. value_kind /= VALUE_LOGICAL .and. &
                value_kind /= VALUE_I64 .and. value_kind /= VALUE_I8 .and. &
                value_kind /= VALUE_I16 .and. value_kind /= VALUE_C4 .and. &
                value_kind /= VALUE_C8) then
                if (.not. (value_kind == VALUE_CLASS_STAR .and. &
                           (node%is_allocatable .or. &
                            declaration_is_assumed_shape(node, context) .or. &
                            declaration_is_assumed_rank(node, context)))) then
                    call unsupported_feature_error('array declaration', node%line, &
                        node%column, &
                        'ffc direct-session lowering only '// &
                        'supports integer, real, and logical arrays', &
                        error_msg)
                    return
                end if
            end if
            if (node%is_allocatable) then
                call lower_allocatable_declaration(node, context, error_msg, &
                    value_kind)
                return
            end if
            ! Complex arrays store real and imaginary parts in two parallel
            ! fixed-size arrays (define_declared_array_symbol); that layout has
            ! no defined ABI for a caller-supplied actual, so dummies, assumed-
            ! shape, and assumed-rank complex arrays stay unsupported here.
            if ((value_kind == VALUE_C4 .or. value_kind == VALUE_C8) .and. &
                (declaration_is_assumed_rank(node, context) .or. &
                declaration_is_assumed_shape(node, context))) then
                call unsupported_feature_error('complex array declaration', &
                    node%line, node%column, &
                    'direct LIRIC session supports complex arrays as '// &
                    'fixed-size local declarations only, not assumed-shape '// &
                    'or assumed-rank dummies', error_msg)
                return
            end if
            ! Assumed-rank dummy arr(..): no static rank, so bind it to the
            ! parameter base and take its rank from the caller's actual; a later
            ! select rank dispatches on that resolved rank (#273).
            if (declaration_is_assumed_rank(node, context)) then
                call lower_assumed_rank_declaration(node, context, value_kind, &
                    error_msg)
                return
            end if
            ! Assumed-shape dummy a(:): no compile-time bound on the colon
            ! dimensions, so bind it to the parameter base and take its extent
            ! from the caller's actual instead of folding the declaration.
            if (declaration_is_assumed_shape(node, context)) then
                call lower_assumed_shape_declaration(node, context, value_kind, &
                    error_msg)
                return
            end if
            ! A named constant a(*) = [...] takes its extent from the array
            ! constructor initializer rather than a caller's actual (only
            ! valid for a dummy argument or a PARAMETER); size it from the
            ! initializer and fall through to the normal fixed-size path.
            if (declaration_is_assumed_size(node, context) .and. &
                declaration_is_parameter_assumed_size_array(node, context)) then
                call get_parameter_assumed_size_extent(node, context, &
                    array_size, error_msg)
                if (len_trim(error_msg) > 0) return
                array_lower_bound = 1
                call define_declared_array_symbol(context, node, node%var_name, &
                    array_lower_bound, array_size, value_kind, error_msg, &
                    is_assumed_size=.true.)
                return
            end if
            ! Assumed-size dummy a(n1, ..., *): the trailing asterisk carries
            ! no compile-time extent, so fold only the leading dimensions and
            ! bind the parameter base without a whole-array size.
            if (declaration_is_assumed_size(node, context)) then
                call lower_assumed_size_declaration(node, context, value_kind, &
                    error_msg)
                return
            end if
            ! A rank-1 local automatic array sized by a runtime expression
            ! (integer :: a(n) with n a dummy/host value): allocate dynamic
            ! storage and record the runtime element count. Fresh locals only;
            ! adjustable-array dummies keep their parameter-base binding.
            if (declaration_is_runtime_local_array(node, context, value_kind)) then
                if (node%is_multi_declaration .and. allocated(node%var_names)) then
                    do i = 1, size(node%var_names)
                        call define_runtime_array_symbol(context, node, &
                            node%var_names(i), value_kind, error_msg)
                        if (len_trim(error_msg) > 0) return
                    end do
                else
                    call define_runtime_array_symbol(context, node, &
                        node%var_name, value_kind, error_msg)
                end if
                return
            end if
            ! A runtime-sized array function result (dimension(n) with dummy n):
            ! its extent does not fold at compile time. The result symbol is
            ! pre-bound to the sret buffer, so skip bound folding and let
            ! define_declared_array_symbol bind the runtime view onto param 0.
            if (declaration_rebinds_runtime_array_result(node, context)) then
                array_lower_bound = 1
                array_size = 0
            else
                call get_array_bounds(node, context, array_lower_bound, &
                    array_size, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            if (node%is_multi_declaration .and. allocated(node%var_names)) then
                do i = 1, size(node%var_names)
                    call define_declared_array_symbol( &
                        context, node, node%var_names(i), array_lower_bound, &
                        array_size, value_kind, error_msg)
                    if (len_trim(error_msg) > 0) return
                end do
            else if (allocated(node%var_name)) then
                call define_declared_array_symbol(context, node, node%var_name, &
                    array_lower_bound, array_size, &
                    value_kind, error_msg)
            else
                error_msg = 'array declaration did not expose a variable name'
            end if
            return
        end if
        call declaration_value_kind(node, value_kind, error_msg, context, node_index)
        if (len_trim(error_msg) > 0) return
        if (node%is_allocatable .and. .not. node%has_intent) then
            ! Allocatable scalars of every supported kind, CHARACTER included:
            ! fixed-length allocatable characters take the deferred descriptor
            ! ABI with their declared width recorded (#348). Dummies keep the
            ! caller-binding paths below; an allocatable dummy must not mint
            ! its own storage.
            call lower_scalar_allocatable_declaration(node, context, value_kind, &
                error_msg)
            return
        end if
        ! A true PARAMETER constant never carries an INTENT. Lazy-mode
        ! standardization restates a dummy (integer, intent(in) :: a) as a
        ! declaration that also sets is_parameter; routing that to the constant
        ! path demands an initializer the dummy has not got. An intent marks it
        ! as the already-bound dummy, so take the normal scalar path, which
        ! benignly refreshes the dummy's kind (#2812).
        if (node%is_parameter .and. .not. node%has_intent) then
            call lower_constant_declaration(node, context, value_kind, error_msg)
            return
        end if
        ! SAVE gives a scalar local static storage that persists across calls,
        ! so it is backed by a global with a once-applied initializer (#1541).
        if (node%is_save) then
            call lower_saved_scalar_declaration(node, node_index, context, &
                value_kind, error_msg)
            return
        end if
        if (node%is_multi_declaration .and. allocated(node%var_names)) then
            do i = 1, size(node%var_names)
                call define_declared_symbol(context, node, node%var_names(i), &
                    value_kind, error_msg)
                if (len_trim(error_msg) > 0) return
            end do
        else if (allocated(node%var_name)) then
            call define_declared_symbol(context, node, node%var_name, &
                value_kind, error_msg)
            if (len_trim(error_msg) > 0) return
            if (node%has_initializer .and. node%initializer_index > 0) then
                if (value_kind == VALUE_CHARACTER) then
                    call lower_character_initializer(context, node%var_name, &
                        node%initializer_index, &
                        error_msg)
                else
                    call lower_scalar_initializer(context, node%var_name, &
                        value_kind, &
                        node%initializer_index, &
                        error_msg)
                end if
            end if
        else
            error_msg = 'scalar declaration did not expose a variable name'
        end if
    end subroutine lower_declaration_entities

    subroutine mark_declared_targets(node, context)
        type(declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer :: i, index

        if (node%is_multi_declaration .and. allocated(node%var_names)) then
            do i = 1, size(node%var_names)
                index = find_symbol_compat(context, node%var_names(i))
                if (index > 0) context%symbols(index)%is_target = .true.
            end do
        else if (allocated(node%var_name)) then
            index = find_symbol_compat(context, node%var_name)
            if (index > 0) context%symbols(index)%is_target = .true.
        end if
    end subroutine mark_declared_targets

    ! A bare DIMENSION statement: it carries the array shape (is_array with
    ! dimension_indices) but names no type, so the variable's type comes from a
    ! separate typed declaration. Lowering the statement on its own has no type
    ! to define, so it is skipped and its shape merged into the typed node.
    logical function declaration_is_bare_dimension(node) result(is_bare)
        type(declaration_node), intent(in) :: node

        is_bare = .false.
        if (.not. node%is_array) return
        if (.not. allocated(node%type_name)) then
            is_bare = .true.
            return
        end if
        is_bare = len_trim(node%type_name) == 0
    end function declaration_is_bare_dimension

    logical function declaration_is_bare_external(node) result(is_bare)
        ! An EXTERNAL statement names a procedure even when it carries the
        ! procedure's result type (character, external :: f). It contributes no
        ! storage; calls resolve through the procedure table.
        type(declaration_node), intent(in) :: node

        is_bare = .false.
        is_bare = node%is_external
    end function declaration_is_bare_external

    logical function declaration_names_procedure(node) result(is_procedure)
        ! True for a PROCEDURE declaration statement, whose type-spec is the
        ! referenced interface name (procedure(iface) :: p) rather than an
        ! intrinsic or derived type.
        type(declaration_node), intent(in) :: node
        integer :: span

        is_procedure = .false.
        if (.not. allocated(node%type_name)) return
        span = min(9, len_trim(node%type_name))
        if (span < 9) return
        is_procedure = lowercase_text(trim(adjustl(node%type_name(1:span)))) == &
                       'procedure'
    end function declaration_names_procedure

    subroutine apply_pending_dimension(context, node)
        ! Give a typed scalar declaration the array shape declared for the same
        ! name by a separate DIMENSION statement (attr_dim_02).
        type(lowering_context_t), intent(in) :: context
        type(declaration_node), intent(inout) :: node
        integer :: n

        do n = 1, context%arena%size
            if (.not. node_exists(context%arena, n)) cycle
            select type (other => context%arena%entries(n)%node)
                type is (declaration_node)
                if (.not. declaration_is_bare_dimension(other)) cycle
                if (.not. allocated(other%var_name)) cycle
                if (.not. same_name(trim(other%var_name), &
                    trim(node%var_name))) cycle
                if (.not. allocated(other%dimension_indices)) return
                node%is_array = .true.
                node%dimension_indices = other%dimension_indices
                return
            end select
        end do
    end subroutine apply_pending_dimension

    subroutine lower_scalar_initializer(context, name, value_kind, init_index, &
            error_msg)
        !! Apply a scalar declaration initializer (integer :: x = 2) by lowering
        !! the initializer expression and storing it into the variable, mirroring
        !! a plain assignment. Without this the variable keeps its zero default.
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(in) :: value_kind, init_index
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        integer :: symbol_index

        call set_empty(error_msg)
        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) return
        select case (value_kind)
        case (VALUE_F32)
            call lower_f32_expression(context%arena, init_index, context, value, &
                error_msg)
        case (VALUE_F64)
            call lower_f64_expression(context%arena, init_index, context, value, &
                error_msg)
        case (VALUE_LOGICAL)
            call lower_logical_expression(context%arena, init_index, context, &
                value, error_msg)
        case (VALUE_I32)
            call lower_i32_expression(context%arena, init_index, context, value, &
                error_msg)
        case (VALUE_I8)
            call lower_i8_expression(context%arena, init_index, context, value, &
                error_msg)
        case (VALUE_I16)
            call lower_i16_expression(context%arena, init_index, context, value, &
                error_msg)
        case (VALUE_I64)
            call lower_i64_expression(context%arena, init_index, context, value, &
                error_msg)
        case (VALUE_C4)
            ! Complex initializers write re/im into the symbol's two slots
            ! directly, so reuse the assignment helper and skip the scalar
            ! value-store path below.
            call lower_c4_assignment(context%arena, init_index, symbol_index, &
                context, error_msg)
            return
        case (VALUE_C8)
            call lower_c8_assignment(context%arena, init_index, symbol_index, &
                context, error_msg)
            return
        case default
            return
        end select
        if (len_trim(error_msg) > 0) return
        context%symbols(symbol_index)%value = value
        if (context%symbols(symbol_index)%has_address .and. &
            context%symbols(symbol_index)%is_reference) then
            call store_reference_value(context, symbol_index, value, error_msg)
        end if
    end subroutine lower_scalar_initializer

    subroutine lower_character_initializer(context, name, init_index, error_msg)
        !! Apply a fixed-length character declaration initializer
        !! (character(len=N) :: s = "...") by folding the literal, padding to
        !! the declared width, and materialising it into the symbol's storage.
        !! Without this the symbol keeps a null value pointer and any read
        !! (trim, len_trim, print, concat) dereferences garbage.
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(in) :: init_index
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: literal_text
        character(len=64) :: string_name
        logical :: fold_ok
        integer :: symbol_index
        type(lr_operand_desc_t) :: value

        call set_empty(error_msg)
        symbol_index = find_symbol_compat(context, name)
        if (symbol_index <= 0) return
        if (context%symbols(symbol_index)%is_runtime_fixed_character) then
            call lower_runtime_fixed_char_assignment(context%arena, init_index, &
                context, symbol_index, error_msg)
            return
        end if
        call concat_character_literals(context%arena, init_index, literal_text, &
            fold_ok)
        if (.not. fold_ok) then
            call unsupported_feature_error('character initializer', 0, 0, &
                'only character-literal initializers are supported by direct '// &
                'LIRIC session', error_msg)
            return
        end if
        call normalize_character_literal( &
            literal_text, context%symbols(symbol_index)%character_length)
        context%string_literal_count = context%string_literal_count + 1
        string_name = ffc_unit_global_name( &
            context, 'char.', context%string_literal_count)
        call materialize_liric_string(context%session, trim(string_name), &
            literal_text, &
            value, &
            error_msg)
        if (len_trim(error_msg) > 0) return
        if ((context%symbols(symbol_index)%is_target .or. &
            context%symbols(symbol_index)%is_pointer) .and. &
            context%symbols(symbol_index)%has_address) then
            if (.not. emit_memcpy(context%session, &
                context%symbols(symbol_index)%address, value, &
                i64_immediate(context%session, int( &
                context%symbols(symbol_index)%character_length + 1, &
                c_int64_t)), error_msg)) return
            context%symbols(symbol_index)%value = &
                context%symbols(symbol_index)%address
        else
            context%symbols(symbol_index)%value = value
        end if
        context%symbols(symbol_index)%has_character_value = .true.
    end subroutine lower_character_initializer

    subroutine define_declared_symbol(context, node, name, value_kind, error_msg)
        type(lowering_context_t), intent(inout) :: context
        type(declaration_node), intent(in) :: node
        character(len=*), intent(in) :: name
        integer, intent(in) :: value_kind
        character(len=:), allocatable, intent(out) :: error_msg
        if (value_kind == VALUE_CHARACTER) then
            call define_declared_character_symbol(context, node, name, error_msg)
        else if (value_kind == VALUE_CLASS_STAR) then
            call define_declared_class_star_symbol(context, name, error_msg)
        else
            call define_symbol(context, name, value_kind, error_msg)
        end if
        if (len_trim(error_msg) == 0 .and. value_kind == VALUE_LOGICAL) then
            call set_declared_logical_kind(context, name, node%resolved_kind_value)
        end if
    end subroutine define_declared_symbol

    subroutine set_declared_logical_kind(context, name, kind_value)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(in) :: kind_value
        integer :: index

        index = find_symbol_compat(context, name)
        if (index <= 0) return
        select case (kind_value)
        case (1, 2, 4, 8)
            context%symbols(index)%logical_kind_bytes = kind_value
        case default
            ! The default logical representation in this lowering is i32.
            context%symbols(index)%logical_kind_bytes = 4
        end select
    end subroutine set_declared_logical_kind

    subroutine define_declared_class_star_symbol(context, name, error_msg)
        ! A class(*) dummy: the parameter pointer addresses a 16-byte
        ! {void* data; i64 type_id} descriptor (#141). data is at offset 0 and
        ! the runtime type id at offset 8. A local class(*) allocatable gets the
        ! same descriptor layout in a stack slot, allocated empty and populated
        ! by a typed allocate (#273).
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index

        index = find_symbol_compat(context, name)
        if (index <= 0) then
            call define_local_class_star_symbol(context, name, error_msg)
            return
        end if
        if (.not. context%symbols(index)%is_parameter) then
            call define_local_class_star_symbol(context, name, error_msg)
            return
        end if
        context%symbols(index)%value_kind = VALUE_CLASS_STAR
        if (.not. emit_ptr_offset(context%session, &
            context%symbols(index)%address, 0_c_int64_t, &
            context%symbols(index)%deferred_data, error_msg)) return
        if (.not. emit_ptr_offset(context%session, &
            context%symbols(index)%address, 8_c_int64_t, &
            context%symbols(index)%deferred_length, error_msg)) return
        call set_empty(error_msg)
    end subroutine define_declared_class_star_symbol

    subroutine define_local_class_star_symbol(context, name, error_msg)
        ! A local class(*) allocatable: stack-allocate the 16-byte
        ! {void* data; i64 type_id} descriptor, zero both slots (unallocated),
        ! and expose the slot addresses through deferred_data/deferred_length so
        ! select type and a typed allocate share the dummy descriptor path (#273).
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index

        index = find_symbol_compat(context, name)
        if (index > 0) then
            if (context%symbols(index)%value_kind == VALUE_CLASS_STAR) then
                call set_empty(error_msg)
                return
            end if
            ! A declaration may be visited after an instruction has already
            ! materialised a provisional scalar symbol. The explicit class(*)
            ! declaration owns that binding; replace the provisional kind and
            ! install the canonical descriptor below.
            context%symbols(index)%value_kind = VALUE_CLASS_STAR
            context%symbols(index)%is_allocatable = .true.
        else
            call grow_symbols(context)
            index = context%symbol_count + 1
            context%symbols(index)%name = trim(name)
            context%symbols(index)%value_kind = VALUE_CLASS_STAR
            context%symbols(index)%is_allocatable = .true.
            context%symbol_count = index
        end if
        if (.not. emit_alloca_bytes(context%session, &
            i64_immediate(context%session, 16_c_int64_t), &
            context%symbols(index)%address, error_msg)) return
        if (.not. emit_ptr_offset(context%session, &
            context%symbols(index)%address, 0_c_int64_t, &
            context%symbols(index)%deferred_data, error_msg)) return
        if (.not. emit_ptr_offset(context%session, &
            context%symbols(index)%address, 8_c_int64_t, &
            context%symbols(index)%deferred_length, error_msg)) return
        if (.not. emit_ptr_store(context%session, null_ptr_operand(context), &
            context%symbols(index)%deferred_data, error_msg)) return
        if (.not. emit_i64_store(context%session, &
            i64_immediate(context%session, 0_c_int64_t), &
            context%symbols(index)%deferred_length, error_msg)) return
        call set_empty(error_msg)
    end subroutine define_local_class_star_symbol
    subroutine lower_parameter_declaration(node, context, error_msg)
        type(parameter_declaration_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: symbol_index, value_kind, character_length, declared_index
        character(len=:), allocatable :: declared_type
        if (.not. allocated(node%name)) then
            error_msg = 'parameter declaration did not expose a name'
            return
        end if
        if (node%is_array) then
            call unsupported_feature_error('array parameter declaration', &
                node%line, node%column, &
                'array parameters are not supported '// &
                'by direct LIRIC session', error_msg)
            return
        end if
        if (allocated(node%type_name)) then
            call type_name_value_kind(node%type_name, node%line, node%column, &
                value_kind, error_msg, context)
            if (len_trim(error_msg) > 0) return
        else
            value_kind = VALUE_I32
        end if
        symbol_index = find_symbol_compat(context, node%name)
        if (symbol_index <= 0) then
            error_msg = 'parameter declaration did not match a dummy argument: '// &
                trim(node%name)
            return
        end if
        if (.not. context%symbols(symbol_index)%is_parameter) then
            error_msg = 'parameter declaration did not match a dummy argument: '// &
                trim(node%name)
            return
        end if
        if (value_kind == VALUE_CHARACTER) then
            ! Both a fixed-length dummy (character(len=N)) and an
            ! assumed-length one (character(len=*)) read their data pointer
            ! from the caller's {data, length} descriptor; a fixed-length
            ! dummy keeps its own declared width N rather than the caller's
            ! runtime length.
            call parse_character_length(node%type_name, character_length, error_msg)
            if (len_trim(error_msg) > 0) return
            if (character_length > 0) then
                call bind_fixed_character_parameter_symbol(context, &
                    symbol_index, character_length, error_msg)
            else
                call bind_character_parameter_symbol(context, symbol_index, &
                    error_msg)
            end if
        else if (value_kind == VALUE_DERIVED) then
            if (allocated(node%type_name)) then
                if (is_class_derived_type_spec(node%type_name)) then
                    call extracted_derived_type_name(node%type_name, declared_type)
                    declared_index = find_derived_type(context, declared_type)
                    call bind_class_dummy_descriptor(context, symbol_index, &
                        declared_index, error_msg)
                else
                    call update_parameter_symbol(context, symbol_index, &
                        value_kind, error_msg)
                end if
            else
                call update_parameter_symbol(context, symbol_index, value_kind, &
                    error_msg)
            end if
        else
            call update_parameter_symbol(context, symbol_index, value_kind, &
                error_msg)
        end if
        if (len_trim(error_msg) > 0) return
        call set_empty(error_msg)
    end subroutine lower_parameter_declaration
    ! Array lowering is included here; keep this unit invalidated when the include changes.
    ! Integer(8) call/index guards and transfer dispatch are part of this unit.
    ! Typed TRANSPOSE also shares this include's complex and logical paths.
    ! Parameter TRANSPOSE initialization uses the same typed array stores.
    ! Typed integer MIN/MAX calls use the i64 comparison wrapper.
    ! Legacy MIN aliases reuse the typed scalar min/max engines.
    subroutine define_symbol(context, name, value_kind, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(in) :: value_kind
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: existing_index
        type(declaration_binding_t) :: binding
        character(len=:), allocatable :: binding_error
        logical :: has_current_binding
        integer :: text_index, binding_index

        has_current_binding = .false.
        if (context%current_declaration_index > 0) then
            call resolve_name_at_node(context%arena, &
                context%current_declaration_index, name, binding, binding_error)
            if (len_trim(binding_error) == 0 .and. binding%found) &
                has_current_binding = .true.
        end if
        text_index = find_symbol_compat(context, name)
        existing_index = text_index
        if (has_current_binding) then
            binding_index = find_symbol_for_binding(context, binding)
            if (binding_index > 0) then
                if (context%symbols(binding_index)%is_parameter) then
                    call update_parameter_symbol(context, binding_index, value_kind, &
                        error_msg)
                    return
                end if
                if (context%symbols(binding_index)%value_kind == value_kind) then
                    call set_empty(error_msg)
                    return
                end if
                existing_index = binding_index
            end if
        end if
        ! A match in an enclosing scope must not be reused: a BLOCK-local
        ! declaration shadows it with a fresh slot so the outer storage is left
        ! intact (#280). Only same-scope matches take the benign-redeclare path.
        if (existing_index > 0 .and. existing_index > context%block_scope_floor) then
            if (context%symbols(existing_index)%is_parameter) then
                call update_parameter_symbol(context, existing_index, value_kind, &
                    error_msg)
                return
            end if
            ! A re-declaration of an existing same-kind symbol is benign (e.g. a
            ! function result variable pre-defined from the result clause and
            ! then declared in the body). True conflicts are caught by FortFront.
            if (context%symbols(existing_index)%value_kind == value_kind) then
                call set_empty(error_msg)
                return
            end if
        end if
        if (value_kind == VALUE_I32) then
            call define_i32_symbol(context, name, error_msg)
        else if (value_kind == VALUE_I8) then
            call define_i8_symbol(context, name, error_msg)
        else if (value_kind == VALUE_I16) then
            call define_i16_symbol(context, name, error_msg)
        else if (value_kind == VALUE_I64) then
            call define_i64_symbol(context, name, error_msg)
        else if (value_kind == VALUE_F32) then
            call define_f32_symbol(context, name, error_msg)
        else if (value_kind == VALUE_F64) then
            call define_f64_symbol(context, name, error_msg)
        else if (value_kind == VALUE_LOGICAL) then
            call define_logical_symbol(context, name, error_msg)
        else if (value_kind == VALUE_CHARACTER) then
            call define_character_symbol(context, name, 1, error_msg)
        else if (value_kind == VALUE_C_PTR) then
            call define_c_ptr_symbol(context, name, error_msg)
        else if (value_kind == VALUE_C4) then
            call define_c4_symbol(context, name, error_msg)
        else if (value_kind == VALUE_C8) then
            call define_c8_symbol(context, name, error_msg)
        else
            error_msg = 'unknown scalar value kind for direct LIRIC session'
        end if
    end subroutine define_symbol
    subroutine update_parameter_symbol(context, index, value_kind, error_msg)
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: index
        integer, intent(in) :: value_kind
        character(len=:), allocatable, intent(out) :: error_msg
        logical :: direct_value
        if (index <= 0 .or. index > context%symbol_count) then
            error_msg = 'parameter index is outside the symbol table'
            return
        end if
        if (.not. context%symbols(index)%is_parameter) then
            error_msg = 'symbol is not a parameter: '//trim(context%symbols(index)%name)
            return
        end if
        ! A BIND(C) VALUE dummy already carries its ABI value in the incoming
        ! parameter vreg. The specification-part redeclaration only supplies
        ! its resolved kind; replacing that vreg with a zero immediate would
        ! silently discard the C argument (#584).
        direct_value = context%current_proc_bind_c .and. &
            context%symbols(index)%is_dummy_argument .and. &
            .not. context%symbols(index)%has_address .and. &
            .not. context%symbols(index)%is_reference
        if (direct_value) then
            call set_empty(error_msg)
            return
        end if
        context%symbols(index)%value_kind = value_kind
        if (value_kind == VALUE_F32) then
            context%symbols(index)%value = liric_f32_immediate(context%session, &
                0.0_c_float)
        else if (value_kind == VALUE_F64) then
            context%symbols(index)%value = liric_f64_immediate(context%session, &
                0.0_c_double)
        else if (value_kind == VALUE_LOGICAL .or. value_kind == VALUE_I32) then
            context%symbols(index)%value = i32_immediate(context%session, 0_c_int64_t)
        else if (value_kind == VALUE_I64) then
            context%symbols(index)%value = i64_immediate(context%session, 0_c_int64_t)
        else if (value_kind == VALUE_I16) then
            context%symbols(index)%value = i16_immediate(context%session, 0_c_int64_t)
        else if (value_kind == VALUE_I8) then
            context%symbols(index)%value = i8_immediate(context%session, 0_c_int64_t)
        else if (value_kind == VALUE_C_PTR) then
            context%symbols(index)%value = null_ptr_operand(context)
        else if (value_kind == VALUE_C4) then
            if (.not. context%symbols(index)%has_address) then
                if (.not. emit_alloca_bytes(context%session, &
                    i64_immediate(context%session, 8_c_int64_t), &
                    context%symbols(index)%address, error_msg)) return
                if (.not. emit_ptr_offset(context%session, &
                    context%symbols(index)%address, 4_c_int64_t, &
                    context%symbols(index)%element_address, error_msg)) return
                context%symbols(index)%has_address = .true.
            else if (.not. emit_ptr_offset(context%session, &
                    context%symbols(index)%address, 4_c_int64_t, &
                    context%symbols(index)%element_address, error_msg)) then
                return
            end if
            context%symbols(index)%value = &
                liric_f32_immediate(context%session, 0.0_c_float)
        else if (value_kind == VALUE_C8) then
            if (.not. context%symbols(index)%has_address) then
                if (.not. emit_alloca_bytes(context%session, &
                    i64_immediate(context%session, 16_c_int64_t), &
                    context%symbols(index)%address, error_msg)) return
                if (.not. emit_ptr_offset(context%session, &
                    context%symbols(index)%address, 8_c_int64_t, &
                    context%symbols(index)%element_address, error_msg)) return
                context%symbols(index)%has_address = .true.
            else if (.not. emit_ptr_offset(context%session, &
                    context%symbols(index)%address, 8_c_int64_t, &
                    context%symbols(index)%element_address, error_msg)) then
                return
            end if
            context%symbols(index)%value = &
                liric_f64_immediate(context%session, 0.0_c_double)
        else if (value_kind == VALUE_DERIVED) then
            ! A class(t) dummy is initially registered from the procedure
            ! signature, before its specification-part declaration binds the
            ! class descriptor. Keep that signature update harmless; the
            ! declaration path above installs the descriptor once the declared
            ! type is available.
            call set_empty(error_msg)
        else
            error_msg = 'unsupported parameter declaration value kind'
            return
        end if
        call set_empty(error_msg)
    end subroutine update_parameter_symbol
    subroutine define_i32_symbol(context, name, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate integer declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_I32
        context%symbols(index)%value = i32_immediate(context%session, 0_c_int64_t)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_i32_symbol

    subroutine define_i64_symbol(context, name, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate integer(8) declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_I64
        context%symbols(index)%value = i64_immediate(context%session, 0_c_int64_t)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_i64_symbol

    subroutine define_i8_symbol(context, name, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate integer(1) declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_I8
        context%symbols(index)%value = i8_immediate(context%session, 0_c_int64_t)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_i8_symbol

    subroutine define_i16_symbol(context, name, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate integer(2) declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_I16
        context%symbols(index)%value = i16_immediate(context%session, 0_c_int64_t)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_i16_symbol

    subroutine define_f32_symbol(context, name, error_msg)
        use, intrinsic :: iso_c_binding, only: c_float
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate real declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_F32
        context%symbols(index)%value = liric_f32_immediate(context%session, &
            0.0_c_float)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_f32_symbol
    subroutine define_f64_symbol(context, name, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate real declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_F64
        context%symbols(index)%value = liric_f64_immediate(context%session, &
            0.0_c_double)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_f64_symbol
    subroutine define_c4_symbol(context, name, error_msg)
        use, intrinsic :: iso_c_binding, only: c_float
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate complex declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_C4
        ! Alloca re and im slots; re in address, im in element_address.
        if (.not. emit_alloca_bytes(context%session, &
            i64_immediate(context%session, 8_c_int64_t), &
            context%symbols(index)%address, error_msg)) return
        if (.not. emit_ptr_offset(context%session, &
            context%symbols(index)%address, 4_c_int64_t, &
            context%symbols(index)%element_address, error_msg)) return
        context%symbols(index)%has_address = .true.
        context%symbols(index)%value = liric_f32_immediate(context%session, 0.0_c_float)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_c4_symbol
    subroutine define_c8_symbol(context, name, error_msg)
        use, intrinsic :: iso_c_binding, only: c_double
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate complex declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_C8
        if (.not. emit_alloca_bytes(context%session, &
            i64_immediate(context%session, 16_c_int64_t), &
            context%symbols(index)%address, error_msg)) return
        if (.not. emit_ptr_offset(context%session, &
            context%symbols(index)%address, 8_c_int64_t, &
            context%symbols(index)%element_address, error_msg)) return
        context%symbols(index)%has_address = .true.
        context%symbols(index)%value = liric_f64_immediate(context%session, 0.0_c_double)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_c8_symbol
    subroutine define_logical_symbol(context, name, error_msg)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: index
        if (find_symbol_same_scope(context, name) > 0) then
            error_msg = 'duplicate logical declaration: '//trim(name)
            return
        end if
        call grow_symbols(context)
        index = context%symbol_count + 1
        context%symbols(index)%name = trim(name)
        context%symbols(index)%value_kind = VALUE_LOGICAL
        context%symbols(index)%value = i32_immediate(context%session, 0_c_int64_t)
        context%symbol_count = index
        call set_empty(error_msg)
    end subroutine define_logical_symbol
    subroutine lower_assignment(arena, node, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        character(len=:), allocatable :: name
        integer :: symbol_index, element_type
        logical :: handled

        call try_lower_overloaded_assignment(arena, node, context, handled, &
            error_msg)
        if (handled .or. len_trim(error_msg) > 0) return
        ! A named constant is never an assignment target. ffc executed
        ! `integer, parameter :: k = 3; k = 4` and printed 4 while gfortran
        ! refuses (#3021); executing an illegal store is a wrong answer, not
        ! a fast one.
        if (is_identifier(arena, node%target_index)) then
            call get_identifier_name(arena, node%target_index, name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = find_symbol_compat(context, name)
            if (symbol_index > 0 .and. &
                context%symbols(symbol_index)%is_parameter .and. &
                .not. context%symbols(symbol_index)%is_dummy_argument) then
                error_msg = 'cannot assign to named constant: '//trim(name)
                return
            end if
        end if
        ! A spec-section assignment that defines a statement function (the
        ! explicit-program path leaves it as an assignment) emits no code; the
        ! body is inlined at each call site instead.
        if (is_statement_function_definition(arena, node, context)) then
            call set_empty(error_msg)
            return
        end if
        select type (target => arena%entries(node%target_index)%node)
            type is (call_or_subscript_node)
            ! a(i) = ... and whole-array a = ... on a named constant array are
            ! illegal too; the identifier guard above does not see them (#3021).
            if (target%base_expr_index == 0 .and. allocated(target%name)) then
                symbol_index = find_symbol_compat(context, target%name)
                if (symbol_index > 0 .and. &
                    context%symbols(symbol_index)%is_parameter .and. &
                    .not. context%symbols(symbol_index)%is_dummy_argument) then
                    error_msg = 'cannot assign to named constant: '// &
                                trim(target%name)
                    return
                end if
            end if
            if (target%base_expr_index > 0) then
                call lower_derived_component_element_assignment(arena, node, &
                    target, context, error_msg)
                return
            end if
            if (.not. is_call_or_subscript_array_section(arena, target, context)) &
                then
                element_type = derived_designator_type(arena, node%target_index, &
                                                       context)
                if (element_type > 0) then
                    call lower_derived_subobject_assignment(arena, &
                        node%target_index, node%value_index, element_type, &
                        context, error_msg)
                    return
                end if
            end if
            call lower_vector_subscript_assignment(arena, node, target, context, &
                handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
            if (is_call_or_subscript_array_section(arena, target, context)) then
                call lower_call_or_subscript_section_assignment(arena, node, target, &
                    context, error_msg)
                return
            end if
            if (target%is_array_access) then
                call lower_array_element_assignment(arena, node, target, context, &
                    value, error_msg)
                return
            end if
            if (is_declared_array_element_ref(target, context)) then
                ! a(i,j) = ... where FortFront left is_array_access unset (array
                ! element write in a program that also defines a module, mirroring
                ! the read-side fallback).
                call lower_array_element_assignment(arena, node, target, context, &
                    value, error_msg)
                return
            end if
            if (allocated(target%name) .and. allocated(target%arg_indices)) then
                symbol_index = find_symbol_compat(context, target%name)
                if (symbol_index > 0) then
                    if (context%symbols(symbol_index)%is_allocatable) then
                        call lower_array_element_assignment(arena, node, target, &
                            context, value, error_msg)
                        return
                    end if
                end if
            end if
            type is (component_access_node)
            call try_lower_complex_component_write(arena, node, target, context, &
                handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
            call lower_derived_component_assignment(arena, node, target, context, &
                value, error_msg)
            return
            type is (array_slice_node)
            if (is_character_substring(arena, node%target_index, context)) then
                call lower_character_substring_assignment(arena, node, context, &
                    error_msg)
                return
            end if
            call lower_array_section_assignment(arena, node, target, context, &
                error_msg)
            return
        end select
        call identifier_name(arena, node%target_index, name, error_msg)
        if (len_trim(error_msg) > 0) return
        symbol_index = resolve_symbol_at_node(context, node%target_index, name)
        if (symbol_index <= 0) then
            symbol_index = find_or_implicit_symbol(context, name, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        if (symbol_index <= 0) then
            error_msg = 'assignment target was not declared: '//trim(name)
            return
        end if
        if (context%symbols(symbol_index)%is_allocatable .and. &
            context%symbols(symbol_index)%is_pointer .and. &
            context%symbols(symbol_index)%array_rank > 0) then
            call lower_pointer_array_whole_assignment(arena, node, symbol_index, &
                                                      context, error_msg)
            return
        end if
        if (context%symbols(symbol_index)%is_allocatable .and. &
            context%symbols(symbol_index)%array_rank > 0) then
            if (context%symbols(symbol_index)%is_derived) then
                call lower_derived_array_whole_assignment(arena, node, context, &
                    symbol_index, handled, error_msg)
                if (handled .or. len_trim(error_msg) > 0) return
            end if
            if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) then
                call lower_allocatable_character_array_assignment(arena, node, &
                    symbol_index, context, handled, error_msg)
                if (handled .or. len_trim(error_msg) > 0) return
            end if
            if (is_alloc_array_result_call(arena, node%value_index, context)) then
                call lower_alloc_array_result_assignment(arena, node%value_index, &
                    symbol_index, context, error_msg)
                return
            end if
            call lower_allocatable_runtime_whole_copy(arena, node, symbol_index, &
                context, handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
            call try_lower_runtime_elemental_assignment(arena, node, &
                symbol_index, context, handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
            if (node_exists(arena, node%value_index)) then
                select type (rhs => arena%entries(node%value_index)%node)
                    type is (array_literal_node)
                    call lower_allocatable_constructor_assignment(arena, rhs, &
                        symbol_index, context, error_msg)
                    return
                end select
            end if
            if (is_scalar_broadcast_to_allocatable(arena, node%value_index, &
                context)) then
                call lower_allocatable_scalar_broadcast(arena, node%value_index, &
                    symbol_index, context, error_msg)
                return
            end if
            if (allocatable_assignment_rhs_is_matmul(arena, node)) then
                call lower_allocatable_matmul_assignment(arena, node, symbol_index, &
                    context, error_msg)
                return
            end if
            call lower_allocatable_elementwise_assignment(arena, node, &
                symbol_index, context, error_msg)
            return
        end if
        if (context%symbols(symbol_index)%is_array) then
            if (is_array_result_call(arena, node%value_index, context)) then
                call lower_array_result_call(arena, node%value_index, &
                    symbol_index, context, error_msg)
                return
            end if
            if (node_exists(arena, node%value_index)) then
                select type (val => arena%entries(node%value_index)%node)
                    type is (array_literal_node)
                    ! A runtime-sized automatic array has no compile-time extent
                    ! to match the constructor against; its whole-array path
                    ! stores the elements into the entry-sized storage.
                    if (context%symbols(symbol_index)%is_runtime_array) then
                        call lower_array_whole_assignment(arena, node, &
                            symbol_index, context, error_msg)
                        return
                    end if
                    call lower_array_constructor_assignment(arena, val, &
                        symbol_index, context, error_msg)
                    return
                class default
                    call lower_array_whole_assignment(arena, node, symbol_index, &
                        context, error_msg)
                    return
                end select
            end if
            if (is_identifier(arena, node%target_index)) then
                call unsupported_feature_error('array assignment target', &
                    get_node_line(arena, node%target_index), &
                    get_node_column(arena, node%target_index), &
                    'whole-array assignment is not supported', error_msg)
            else
                call unsupported_feature_error('array assignment target', &
                    node%line, node%column, &
                    'whole-array assignment is not '// &
                    'supported', error_msg)
            end if
            return
        end if
        if (context%symbols(symbol_index)%is_derived) then
            ! Assignment to an unallocated scalar allocatable derived target
            ! auto-allocates it first (F2018 10.2.1.3), giving the whole-derived
            ! copy a heap instance to write into.
            if (context%symbols(symbol_index)%is_allocatable .and. &
                context%symbols(symbol_index)%array_rank == 0 .and. &
                .not. context%symbols(symbol_index)%has_address) then
                call lower_allocate_scalar_derived(symbol_index, context, error_msg)
                if (len_trim(error_msg) > 0) return
            end if
            call lower_derived_value_assignment(arena, node, context, &
                symbol_index, handled, error_msg)
            if (handled .or. len_trim(error_msg) > 0) return
            call lower_derived_whole_assignment_diagnostic(arena, node, &
                context, symbol_index, &
                error_msg)
            return
        end if
        if (context%symbols(symbol_index)%value_kind == VALUE_I8) then
            call lower_i8_expression(arena, node%value_index, context, value, &
                error_msg)
        else if (context%symbols(symbol_index)%value_kind == VALUE_I16) then
            call lower_i16_expression(arena, node%value_index, context, value, &
                error_msg)
        else if (context%symbols(symbol_index)%value_kind == VALUE_I64) then
            call lower_i64_expression(arena, node%value_index, context, value, &
                error_msg)
        else if (context%symbols(symbol_index)%value_kind == VALUE_F32) then
            ! The operand paths convert an integer or other-kind real value
            ! to the target kind (F2023 10.2.1.3).
            call lower_f32_operand(arena, node%value_index, context, value, &
                error_msg)
        else if (context%symbols(symbol_index)%value_kind == VALUE_F64) then
            call lower_f64_operand(arena, node%value_index, context, value, &
                error_msg)
        else if (context%symbols(symbol_index)%value_kind == VALUE_LOGICAL) then
            call lower_logical_expression(arena, node%value_index, context, &
                value, error_msg)
        else if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER) then
            call lower_character_assignment(arena, node, context, symbol_index, &
                error_msg)
            return
        else if (context%symbols(symbol_index)%value_kind == VALUE_C_PTR) then
            call lower_c_ptr_expression(arena, node%value_index, context, value, &
                error_msg)
        else if (context%symbols(symbol_index)%value_kind == VALUE_C4) then
            call lower_c4_assignment(arena, node%value_index, symbol_index, &
                context, error_msg)
            return
        else if (context%symbols(symbol_index)%value_kind == VALUE_C8) then
            call lower_c8_assignment(arena, node%value_index, symbol_index, &
                context, error_msg)
            return
        else
            call lower_i32_assigned_value(arena, node%value_index, context, &
                value, error_msg)
        end if
        if (len_trim(error_msg) > 0) return
        context%symbols(symbol_index)%value = value
        if (context%symbols(symbol_index)%has_address .and. &
            context%symbols(symbol_index)%is_reference) then
            call store_reference_value(context, symbol_index, value, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        call track_assigned_i32_constant(arena, node%value_index, context, &
            symbol_index)
        call set_empty(error_msg)
    end subroutine lower_assignment

    subroutine lower_i32_assigned_value(arena, value_index, context, value, &
                                        error_msg)
        ! Value for a default-integer variable. A real value converts by
        ! truncation toward zero (F2023 10.2.1.3), unlike subscript or bound
        ! positions where a real is rejected.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: wide_value

        if (scalar_real_expr_kind(arena, value_index, context) == &
            SCALAR_REAL_NONE) then
            call lower_i32_expression(arena, value_index, context, value, &
                                      error_msg)
            return
        end if
        call lower_f64_operand(arena, value_index, context, wide_value, &
                               error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_liric_f64_to_i32(context%session, wide_value, value, &
                                        error_msg)) return
    end subroutine lower_i32_assigned_value

    subroutine track_assigned_i32_constant(arena, value_index, context, symbol_index)
        ! Straight-line constant tracking for plain I32 scalars, scoped to unit
        ! linking: a unit number assigned to a variable (unit = 10) lets
        ! WRITE/READ/REWIND that refer to it by number vs. by name resolve to the
        ! same connection. A non-constant RHS clears the tracked value.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: value_index
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        integer(c_int64_t) :: constant_value
        character(len=:), allocatable :: eval_err

        if (context%symbols(symbol_index)%value_kind /= VALUE_I32) return
        if (context%symbols(symbol_index)%is_parameter) return
        call eval_i32_constant(arena, value_index, context, constant_value, eval_err)
        if (allocated(eval_err)) then
            if (len_trim(eval_err) > 0) then
                context%symbols(symbol_index)%has_unit_const = .false.
                return
            end if
        end if
        context%symbols(symbol_index)%has_unit_const = .true.
        context%symbols(symbol_index)%unit_const = int(constant_value)
    end subroutine track_assigned_i32_constant

    subroutine lower_derived_value_assignment(arena, node, context, &
                                              symbol_index, handled, error_msg)
        ! A derived value computed by a procedure (a defined operation or a
        ! function result) is written through a hidden result pointer. When
        ! the target also appears among the operands, the procedure would
        ! read what it is overwriting, so the value goes to a temporary that
        ! is copied afterwards (F2023 10.2.1.3: the expression is evaluated
        ! before the variable is defined).
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: type_index, temp_index

        handled = .false.
        call set_empty(error_msg)
        if (.not. is_identifier(arena, node%value_index)) then
            type_index = derived_value_type(arena, node%value_index, context)
            if (type_index > 0 .and. &
                expression_names_symbol(arena, node%value_index, &
                                        context%symbols(symbol_index)%name)) then
                call define_derived_temporary(context, type_index, temp_index, &
                                              error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_derived_value_into(arena, node%value_index, context, &
                                              temp_index, handled, error_msg)
                if (.not. handled .or. len_trim(error_msg) > 0) return
                call lower_derived_scalar_copy(context, symbol_index, temp_index, &
                                               error_msg)
                return
            end if
        end if
        call lower_derived_value_into(arena, node%value_index, context, &
                                      symbol_index, handled, error_msg)
    end subroutine lower_derived_value_assignment

    logical function expression_names_symbol(arena, expr_index, name)
        ! Whether an identifier spelled name occurs inside the expression.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: expr_index
        character(len=*), intent(in) :: name
        integer :: i, parent

        expression_names_symbol = .false.
        do i = 1, expr_index - 1
            if (.not. is_identifier(arena, i)) cycle
            select type (id => arena%entries(i)%node)
            type is (identifier_node)
                if (.not. allocated(id%name)) cycle
                if (.not. same_name(id%name, name)) cycle
            end select
            parent = arena%entries(i)%parent_index
            do while (parent > 0 .and. parent <= expr_index)
                if (parent == expr_index) then
                    expression_names_symbol = .true.
                    return
                end if
                parent = arena%entries(parent)%parent_index
            end do
        end do
    end function expression_names_symbol

    subroutine try_lower_overloaded_assignment(arena, node, context, handled, &
            error_msg)
        ! An interface assignment(=) maps `lhs = rhs` to a subroutine call
        ! specific(lhs, rhs) when the operand kinds match a registered overload.
        ! The LHS is the intent(out)/(inout) first dummy, so it is passed by
        ! reference exactly like any 2-argument subroutine call argument.
        type(ast_arena_t), intent(in) :: arena
        type(assignment_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        logical, intent(out) :: handled
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: slot, left_kind, right_kind
        character(len=:), allocatable :: specific
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)
        integer :: assignment_indices(2)

        handled = .false.
        call set_empty(error_msg)
        if (context%operator_count == 0) return
        left_kind = operand_overload_kind(arena, node%target_index, context)
        right_kind = operand_overload_kind(arena, node%value_index, context)
        slot = find_operator(context, '=', left_kind, right_kind, .true., &
            operand_derived_type(arena, node%target_index, context), &
            operand_derived_type(arena, node%value_index, context))
        if (slot == 0) return
        specific = operator_specific_name(context, slot)
        assignment_indices(1) = node%target_index
        assignment_indices(2) = node%value_index
        call prepare_reference_args(arena, assignment_indices, &
            context, VALUE_I32, specific, args, &
            copyback_indices, error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_void_call(context%session, &
            call_emit_name(arena, specific, context), args, error_msg)) return
        call copy_back_reference_args(context, args, copyback_indices, error_msg)
        handled = len_trim(error_msg) == 0
    end subroutine try_lower_overloaded_assignment
    ! Character lowering transitively includes its character-expression tail
    ! and several deferred-character fragments; keep the dependency visible in
    ! this owning unit for FO cache invalidation and deferred-length edits.
    subroutine lower_function_return(node, context, error_msg)
        type(return_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        integer :: idx
        type(lr_operand_desc_t) :: result_value
        idx = context%current_function_result_index
        if (idx <= 0) then
            error_msg = 'function return without a tracked result symbol'
            return
        end if
        select case (context%symbols(idx)%value_kind)
        case (VALUE_I32, VALUE_LOGICAL, VALUE_F32, VALUE_F64)
            call load_function_result_value(context, idx, result_value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_ret_i32_operand(context%session, result_value, &
                error_msg)) return
            context%current_block_terminated = .true.
        case (VALUE_I64)
            call load_function_result_value(context, idx, result_value, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_ret_i64_operand(context%session, result_value, &
                error_msg)) return
            context%current_block_terminated = .true.
        case default
            call unsupported_feature_error('return from non-scalar function', &
                node%line, node%column, &
                'only integer, logical and real '// &
                'function returns are supported', &
                error_msg)
        end select
    end subroutine lower_function_return
    subroutine lower_stop(arena, node, context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        type(stop_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        if (node%stop_code_index <= 0) then
            value = i32_immediate(context%session, 0_c_int64_t)
            call set_empty(error_msg)
        else
            call lower_i32_expression(arena, node%stop_code_index, context, &
                value, error_msg)
        end if
    end subroutine lower_stop

    subroutine emit_stop_banner(node, code_value, context, error_msg)
        ! gfortran writes a STOP banner to stderr (fd 2): "STOP <message>" for a
        ! character message, "STOP <n>" for any integer stop code. Bare stop
        ! prints nothing. Match that via dprintf(2, ...).
        type(stop_node), intent(in) :: node
        type(lr_operand_desc_t), intent(in) :: code_value
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: fa(3), fmtop, msgop
        character(len=:), allocatable :: msg_text
        integer(c_int32_t) :: fmt_gid, msg_gid
        character(len=64) :: gname

        call set_empty(error_msg)
        if (allocated(node%stop_message)) then
            call strip_literal_quotes(node%stop_message, msg_text)
            context%string_literal_count = context%string_literal_count + 1
            gname = ffc_unit_global_name( &
                context, 'stop.msg.', context%string_literal_count)
            call create_printf_format_global(context%session, trim(gname), &
                msg_text, msg_gid, error_msg)
            if (len_trim(error_msg) > 0) return
            msgop = printf_format_ptr(context%session, msg_gid)
            context%string_literal_count = context%string_literal_count + 1
            gname = ffc_unit_global_name( &
                context, 'stop.fmt.', context%string_literal_count)
            call create_printf_format_global(context%session, trim(gname), &
                'STOP %s'//achar(10), fmt_gid, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            fmtop = printf_format_ptr(context%session, fmt_gid)
            fa(1) = i32_immediate(context%session, 2_c_int64_t)
            fa(2) = fmtop
            fa(3) = msgop
            if (.not. emit_dprintf(context%session, fa, error_msg)) return
        else if (node%stop_code_index > 0) then
            context%string_literal_count = context%string_literal_count + 1
            gname = ffc_unit_global_name( &
                context, 'stop.fmt.', context%string_literal_count)
            call create_printf_format_global(context%session, trim(gname), &
                'STOP %d'//achar(10), fmt_gid, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            fmtop = printf_format_ptr(context%session, fmt_gid)
            fa(1) = i32_immediate(context%session, 2_c_int64_t)
            fa(2) = fmtop
            fa(3) = code_value
            if (.not. emit_dprintf(context%session, fa, error_msg)) return
        end if
        call set_empty(error_msg)
    end subroutine emit_stop_banner

    subroutine lower_error_stop(arena, node, context, value, error_msg)
        ! ERROR STOP terminates with an error code: the given integer code, or 1
        ! when none is supplied. A character-valued stop expression is a
        ! message, not an integer termination code, and uses the default code.
        type(ast_arena_t), intent(in) :: arena
        type(error_stop_node), intent(in) :: node
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        if (node%error_code_index <= 0) then
            value = i32_immediate(context%session, 1_c_int64_t)
            call set_empty(error_msg)
        else if (is_character_operand(arena, node%error_code_index, context)) then
            value = i32_immediate(context%session, 1_c_int64_t)
            call set_empty(error_msg)
        else
            call lower_i32_expression(arena, node%error_code_index, context, &
                value, error_msg)
        end if
    end subroutine lower_error_stop

    subroutine emit_error_stop_banner(arena, node, code_value, context, error_msg)
        ! gfortran writes "ERROR STOP <message>" / "ERROR STOP <n>" / "ERROR STOP"
        ! to stderr. Mirror emit_stop_banner with the ERROR STOP prefix.
        type(ast_arena_t), intent(in) :: arena
        type(error_stop_node), intent(in) :: node
        type(lr_operand_desc_t), intent(in) :: code_value
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: fa(3), fmtop, msgop, dynamic_msg
        type(lr_operand_desc_t) :: dynamic_length
        character(len=:), allocatable :: msg_text
        logical :: literal_message
        integer(c_int32_t) :: fmt_gid, msg_gid
        character(len=64) :: gname

        call set_empty(error_msg)
        literal_message = .false.
        if (allocated(node%error_message)) then
            literal_message = len_trim(node%error_message) > 0
        end if
        if (literal_message) then
            call strip_literal_quotes(node%error_message, msg_text)
            context%string_literal_count = context%string_literal_count + 1
            gname = ffc_unit_global_name( &
                context, 'estop.msg.', context%string_literal_count)
            call create_printf_format_global(context%session, trim(gname), &
                msg_text, msg_gid, error_msg)
            if (len_trim(error_msg) > 0) return
            msgop = printf_format_ptr(context%session, msg_gid)
            context%string_literal_count = context%string_literal_count + 1
            gname = ffc_unit_global_name( &
                context, 'estop.fmt.', context%string_literal_count)
            call create_printf_format_global(context%session, trim(gname), &
                'ERROR STOP %s'//achar(10), fmt_gid, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            fmtop = printf_format_ptr(context%session, fmt_gid)
            fa(1) = i32_immediate(context%session, 2_c_int64_t)
            fa(2) = fmtop
            fa(3) = msgop
            if (.not. emit_dprintf(context%session, fa, error_msg)) return
        else if (node%error_code_index > 0 .and. &
                 is_character_operand(arena, node%error_code_index, context)) then
            call char_expr_operands(arena, node%error_code_index, context, &
                                    dynamic_msg, dynamic_length, error_msg)
            if (len_trim(error_msg) > 0) return
            context%string_literal_count = context%string_literal_count + 1
            gname = ffc_unit_global_name( &
                context, 'estop.fmt.', context%string_literal_count)
            call create_printf_format_global(context%session, trim(gname), &
                'ERROR STOP %s'//achar(10), fmt_gid, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            fmtop = printf_format_ptr(context%session, fmt_gid)
            ! The runtime maps Fortran unit 0 to stderr; descriptor 2 is the
            ! POSIX file descriptor used by the variadic dprintf path.
            fa(1) = i32_immediate(context%session, 0_c_int64_t)
            if (.not. emit_liric_write_string_operand(context%session, fa(1), &
                    fmtop, dynamic_msg, error_msg)) return
        else if (node%error_code_index > 0) then
            context%string_literal_count = context%string_literal_count + 1
            gname = ffc_unit_global_name( &
                context, 'estop.fmt.', context%string_literal_count)
            call create_printf_format_global(context%session, trim(gname), &
                'ERROR STOP %d'//achar(10), fmt_gid, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            fmtop = printf_format_ptr(context%session, fmt_gid)
            fa(1) = i32_immediate(context%session, 2_c_int64_t)
            fa(2) = fmtop
            fa(3) = code_value
            if (.not. emit_dprintf(context%session, fa, error_msg)) return
        end if
        call set_empty(error_msg)
    end subroutine emit_error_stop_banner
    subroutine lower_subroutine_call(arena, node_index, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name, call_name
        integer, allocatable :: arg_indices(:)
        integer, allocatable :: alt_labels(:)
        type(lr_operand_desc_t), allocatable :: args(:)
        integer, allocatable :: copyback_indices(:)
        integer :: call_arg_count
        integer :: call_arg_kinds(MAX_PROC_ARGS)
        integer :: call_arg_ranks(MAX_PROC_ARGS)
        integer :: i
        logical :: handled
        call get_subroutine_call_name(arena, node_index, name, error_msg)
        if (len_trim(error_msg) > 0) return
        ! Indirect subroutine call through a procedure pointer (B3d).
        if (is_proc_pointer_call(context, name)) then
            call lower_void_proc_ptr_call(arena, node_index, context, error_msg)
            return
        end if
        call get_subroutine_call_arg_indices(arena, node_index, arg_indices, &
            error_msg)
        if (len_trim(error_msg) > 0) return
        ! `*label` actual arguments are alternate-return specifiers, not passed
        ! arguments: split them off before argument analysis (#353).
        call split_alt_return_args(arena, arg_indices, alt_labels)
        ! Resolve generic -> specific (#249 B7c).
        call_arg_count = 0
        call_arg_kinds = VALUE_I32
        call_arg_ranks = 0
        if (allocated(arg_indices)) then
            call_arg_count = min(size(arg_indices), MAX_PROC_ARGS)
            do i = 1, call_arg_count
                call_arg_kinds(i) = expression_value_kind(arena, arg_indices(i), &
                    context, VALUE_I32)
                call_arg_ranks(i) = expression_value_rank(arena, arg_indices(i), &
                    context)
            end do
        end if
        call reject_monomorphized_call(context, trim(name), &
                                       get_node_line(arena, node_index), &
                                       get_node_column(arena, node_index), &
                                       error_msg)
        if (len_trim(error_msg) > 0) return
        call_name = degeneric_call_name(context, name, call_arg_count, call_arg_kinds, &
            call_arg_ranks)
        if (same_name(call_name, 'get_command_argument')) then
            call lower_get_command_argument(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'c_f_strpointer')) then
            call lower_c_f_strpointer(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'c_f_pointer')) then
            call lower_c_f_pointer(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'c_f_procpointer')) then
            call lower_c_f_procpointer(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'move_alloc')) then
            call lower_move_alloc(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'cpu_time')) then
            call lower_cpu_time(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'system_clock')) then
            call lower_system_clock(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'random_number')) then
            call lower_random_number(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'random_seed')) then
            call lower_random_seed(arena, arg_indices, context, error_msg)
            return
        end if
        if (same_name(call_name, 'date_and_time')) then
            call lower_date_and_time(arena, arg_indices, context, error_msg)
            return
        end if
        if (is_atomic_subroutine(call_name) .and. &
            external_procedure_index(context, call_name) <= 0) then
            call lower_atomic_call(arena, lowercase_text(trim(call_name)), &
                                   arg_indices, context, error_msg)
            return
        end if
        if (is_collective_subroutine(call_name) .and. &
            external_procedure_index(context, call_name) <= 0) then
            call lower_collective_call(arena, lowercase_text(trim(call_name)), &
                                       arg_indices, context, error_msg)
            return
        end if
        if (is_method_subroutine_call(call_name)) then
            call lower_method_subroutine_call(arena, call_name, arg_indices, &
                context, error_msg)
            return
        end if
        call try_lower_elemental_subroutine_array_call(arena, call_name, &
            arg_indices, context, handled, error_msg)
        if (len_trim(error_msg) > 0 .or. handled) return
        if (external_procedure_index(context, call_name) > 0) then
            if (context%external_procedures( &
                external_procedure_index(context, call_name))%by_reference) then
                call lower_module_proc_void_call(arena, node_index, &
                    external_procedure_index(context, call_name), context, &
                    error_msg)
            else
                call lower_external_void_call(arena, node_index, &
                    external_procedure_index(context, call_name), context, &
                    error_msg)
            end if
            return
        end if
        if (same_name(call_name, 'exit')) then
            call lower_exit_intrinsic(arena, arg_indices, context, error_msg)
            return
        end if
        ! GNU SLEEP(seconds) takes its argument by value; a user procedure of
        ! that name keeps the ordinary reference call.
        if (same_name(call_name, 'sleep') .and. &
            .not. name_is_visible_procedure(arena, 'sleep')) then
            call lower_sleep_intrinsic(arena, arg_indices, context, error_msg)
            return
        end if
        call prepare_reference_args(arena, arg_indices, context, VALUE_I32, &
            call_name, args, copyback_indices, error_msg)
        if (len_trim(error_msg) > 0) return
        if (size(alt_labels) > 0) then
            call emit_alt_return_call(arena, node_index, &
                call_emit_name(arena, call_name, context), args, alt_labels, &
                copyback_indices, context, error_msg)
            return
        end if
        if (.not. emit_call_with_optional_padding(context, &
            call_emit_name(arena, call_name, context), args, error_msg)) &
            return
        call copy_back_reference_args(context, args, copyback_indices, error_msg)
    end subroutine lower_subroutine_call

    logical function is_atomic_subroutine(name)
        character(len=*), intent(in) :: name

        select case (lowercase_text(trim(name)))
        case ('atomic_define', 'atomic_ref', 'atomic_cas', 'atomic_add', &
                'atomic_and', 'atomic_or', 'atomic_xor', 'atomic_fetch_add', &
                'atomic_fetch_and', 'atomic_fetch_or', 'atomic_fetch_xor')
            is_atomic_subroutine = .true.
        case default
            is_atomic_subroutine = .false.
        end select
    end function is_atomic_subroutine

    logical function is_collective_subroutine(name)
        character(len=*), intent(in) :: name

        select case (lowercase_text(trim(name)))
        case ('co_sum', 'co_min', 'co_max', 'co_broadcast', 'co_reduce')
            is_collective_subroutine = .true.
        case default
            is_collective_subroutine = .false.
        end select
    end function is_collective_subroutine

    subroutine lower_sleep_intrinsic(arena, arg_indices, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, allocatable, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: sleep_args(1)

        call set_empty(error_msg)
        if (.not. allocated(arg_indices)) then
            error_msg = 'sleep requires one integer argument'
            return
        end if
        if (size(arg_indices) /= 1) then
            error_msg = 'sleep requires one integer argument'
            return
        end if
        call lower_i32_expression(arena, arg_indices(1), context, sleep_args(1), &
            error_msg)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_void_call(context%session, 'sleep', sleep_args, error_msg)) &
            return
    end subroutine lower_sleep_intrinsic

    subroutine lower_exit_intrinsic(arena, arg_indices, context, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, allocatable, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: status
        type(lr_operand_desc_t) :: exit_args(1)
        call set_empty(error_msg)
        if (allocated(arg_indices)) then
            if (size(arg_indices) > 0) then
                call lower_i32_expression(arena, arg_indices(1), context, &
                    status, error_msg)
                if (len_trim(error_msg) > 0) return
            else
                status = i32_immediate(context%session, 0_c_int64_t)
            end if
        else
            status = i32_immediate(context%session, 0_c_int64_t)
        end if
        exit_args(1) = status
        if (.not. emit_void_call(context%session, 'exit', exit_args, error_msg)) &
            return
    end subroutine lower_exit_intrinsic

    subroutine lower_cpu_time(arena, arg_indices, context, error_msg)
        ! cpu_time(t): t = processor time in seconds (real). The intent(out)
        ! argument must be a declared real scalar.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        type(lr_operand_desc_t) :: wide_value
        integer :: symbol_index

        call intrinsic_out_scalar(arena, arg_indices, context, 'cpu_time', &
            VALUE_F32, symbol_index, error_msg, allow_f64=.true.)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_cpu_time_value(context%session, value, error_msg)) return
        if (context%symbols(symbol_index)%value_kind == VALUE_F64) then
            if (.not. emit_liric_f32_to_f64(context%session, value, wide_value, &
                error_msg)) return
            value = wide_value
        end if
        call store_intrinsic_scalar_result(context, symbol_index, value, error_msg)
    end subroutine lower_cpu_time

    subroutine lower_system_clock(arena, arg_indices, context, error_msg)
        ! system_clock(count, count_rate, count_max): the runtime clock uses
        ! seconds, so its rate is one and its count range is the default
        ! integer range.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        integer :: actual_indices(3), symbol_index, positional_count
        integer :: i, value_index
        character(len=:), allocatable :: keyword
        character(len=10) :: names(3)

        call set_empty(error_msg)
        if (size(arg_indices) > 3) then
            error_msg = 'system_clock accepts at most three arguments'
            return
        end if
        actual_indices = 0
        names = [character(len=10) :: 'count', 'count_rate', 'count_max']
        positional_count = 0
        do i = 1, size(arg_indices)
            call unwrap_intrinsic_arg(arena, arg_indices(i), keyword, value_index)
            if (len_trim(keyword) == 0) then
                positional_count = positional_count + 1
                if (positional_count > 3) then
                    error_msg = 'system_clock accepts at most three arguments'
                    return
                end if
                actual_indices(positional_count) = value_index
            else
                if (same_name(keyword, names(1))) then
                    value_index = 1
                else if (same_name(keyword, names(2))) then
                    value_index = 2
                else if (same_name(keyword, names(3))) then
                    value_index = 3
                else
                    error_msg = 'unknown system_clock keyword: '//trim(keyword)
                    return
                end if
                if (actual_indices(value_index) /= 0) then
                    error_msg = 'system_clock argument supplied more than once'
                    return
                end if
                call unwrap_intrinsic_arg(arena, arg_indices(i), keyword, &
                    actual_indices(value_index))
            end if
        end do
        if (actual_indices(1) /= 0) then
            call intrinsic_out_scalar(arena, actual_indices(1:1), context, &
                'system_clock', VALUE_I32, symbol_index, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_system_clock_value(context%session, value, error_msg)) &
                return
            call store_intrinsic_scalar_result(context, symbol_index, value, &
                error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        if (actual_indices(2) /= 0) then
            call intrinsic_out_scalar(arena, actual_indices(2:2), context, &
                'system_clock', VALUE_I32, symbol_index, error_msg)
            if (len_trim(error_msg) > 0) return
            value = i32_immediate(context%session, 1_c_int64_t)
            call store_intrinsic_scalar_result(context, symbol_index, value, &
                error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        if (actual_indices(3) /= 0) then
            call intrinsic_out_scalar(arena, actual_indices(3:3), context, &
                'system_clock', VALUE_I32, symbol_index, error_msg)
            if (len_trim(error_msg) > 0) return
            value = i32_immediate(context%session, &
                int(huge(0_c_int32_t), c_int64_t))
            call store_intrinsic_scalar_result(context, symbol_index, value, &
                error_msg)
        end if
    end subroutine lower_system_clock

    subroutine lower_random_number(arena, arg_indices, context, error_msg)
        ! random_number(harvest): every element of harvest gets a pseudo-random
        ! real in [0,1) (F2023 16.9.170). A real scalar or a whole real array
        ! of static size is supported.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value
        integer :: symbol_index

        if (random_number_array_harvest(arena, arg_indices, context, error_msg)) &
            return
        if (len_trim(error_msg) > 0) return
        call intrinsic_out_scalar(arena, arg_indices, context, 'random_number', &
            VALUE_F32, symbol_index, error_msg, allow_f64=.true.)
        if (len_trim(error_msg) > 0) return
        if (.not. emit_random_number_value(context%session, value, error_msg, &
            real8=context%symbols(symbol_index)%value_kind == VALUE_F64)) return
        call store_intrinsic_scalar_result(context, symbol_index, value, error_msg)
    end subroutine lower_random_number

    logical function random_number_array_harvest(arena, arg_indices, context, &
                                                 error_msg) result(handled)
        ! Fill a whole real array harvest through the runtime. False, with no
        ! error, when the argument is not an array name.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: name
        integer :: symbol_index, count

        handled = .false.
        call set_empty(error_msg)
        if (size(arg_indices) /= 1) return
        if (.not. is_identifier(arena, arg_indices(1))) return
        call get_identifier_name(arena, arg_indices(1), name, error_msg)
        if (len_trim(error_msg) > 0) return
        symbol_index = resolve_symbol_at_node(context, arg_indices(1), name)
        if (symbol_index <= 0) return
        if (context%symbols(symbol_index)%array_rank <= 0) return
        if (context%symbols(symbol_index)%value_kind /= VALUE_F32 .and. &
            context%symbols(symbol_index)%value_kind /= VALUE_F64) then
            error_msg = 'random_number harvest must be real: '//trim(name)
            return
        end if
        count = effective_array_extent(context, symbol_index)
        if (count <= 0 .or. context%symbols(symbol_index)%is_allocatable) then
            error_msg = 'unsupported random_number harvest: direct LIRIC session '// &
                'supports real arrays of static size: '//trim(name)
            return
        end if
        if (.not. emit_random_fill(context%session, &
            context%symbols(symbol_index)%element_address, &
            i64_immediate(context%session, int(count, c_int64_t)), &
            context%symbols(symbol_index)%value_kind == VALUE_F64, error_msg)) &
            return
        handled = .true.
    end function random_number_array_harvest

    subroutine lower_random_seed(arena, arg_indices, context, error_msg)
        ! random_seed([size=n] | [put=seed] | [get=seed]): control the
        ! generator RANDOM_NUMBER draws from. The runtime owns the seed state
        ! (_ffc_random_seed_*), so the size and the PUT/GET semantics live in
        ! one place instead of being duplicated in emitted code. Exactly one
        ! keyword per call is supported, which covers every corpus use.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: value, address
        character(len=:), allocatable :: kw_name
        integer :: kw_value, symbol_index
        integer :: size_arg_indices(1)

        call set_empty(error_msg)
        if (size(arg_indices) == 0) then
            if (.not. emit_random_seed_default(context%session, error_msg)) return
            return
        end if
        if (size(arg_indices) /= 1) then
            error_msg = 'random_seed supports one of size=, put= or get= per call'
            return
        end if
        call reshape_keyword_arg(arena, arg_indices(1), kw_name, kw_value)
        if (kw_name == 'size') then
            size_arg_indices(1) = kw_value
            call intrinsic_out_scalar(arena, size_arg_indices, context, 'random_seed', &
                VALUE_I32, symbol_index, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_random_seed_size(context%session, value, error_msg)) return
            call store_intrinsic_scalar_result(context, symbol_index, value, &
                error_msg)
            return
        end if
        if (kw_name /= 'put') then
            if (kw_name /= 'get') then
                error_msg = 'random_seed argument must be size=, put= or get='
                return
            end if
        end if
        call default_integer_array_address(arena, kw_value, context, &
            'random_seed put=/get=', address, error_msg)
        if (len_trim(error_msg) > 0) return
        if (kw_name == 'put') then
            if (.not. emit_random_seed_put(context%session, address, error_msg)) &
                return
        else
            if (.not. emit_random_seed_get(context%session, address, error_msg)) &
                return
        end if
    end subroutine lower_random_seed

    subroutine default_integer_array_address(arena, node_index, context, &
            name, address, error_msg)
        ! Base address of the default-integer array an intrinsic argument
        ! names. An allocatable's storage is behind its descriptor, so load
        ! the data pointer; an explicit-shape array is its own storage.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        type(lr_operand_desc_t), intent(out) :: address
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=:), allocatable :: id_name
        integer :: symbol_index

        if (.not. is_identifier(arena, node_index)) then
            error_msg = name//' argument must be a default integer array'
            return
        end if
        call get_identifier_name(arena, node_index, id_name, error_msg)
        if (len_trim(error_msg) > 0) return
        symbol_index = resolve_symbol_at_node(context, node_index, id_name)
        if (symbol_index <= 0) then
            error_msg = name//' argument is not declared: '//trim(id_name)
            return
        end if
        if (.not. context%symbols(symbol_index)%is_array .or. &
            context%symbols(symbol_index)%value_kind /= VALUE_I32) then
            error_msg = name//' argument must be a default integer array: '// &
                        trim(id_name)
            return
        end if
        if (context%symbols(symbol_index)%is_allocatable) then
            if (.not. emit_ptr_load(context%session, &
                context%symbols(symbol_index)%allocatable_descriptor_address, &
                address, error_msg)) return
            call set_empty(error_msg)
            return
        end if
        address = context%symbols(symbol_index)%element_address
        call set_empty(error_msg)
    end subroutine default_integer_array_address

    subroutine lower_date_and_time(arena, arg_indices, context, error_msg)
        ! date_and_time([date] [, time] [, zone] [, values]) (16.9.59). The
        ! runtime reads the clock once and then fills each present argument.
        ! Character arguments are fixed-length local variables, as for
        ! get_command_argument.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=:), allocatable, intent(out) :: error_msg
        character(len=6), parameter :: names(4) = &
            [character(len=6) :: 'date', 'time', 'zone', 'values']
        type(lr_operand_desc_t) :: address, text_args(3), no_args(0)
        character(len=:), allocatable :: keyword, var_name
        integer :: actual(4), i, slot, value_index, symbol_index, length

        call set_empty(error_msg)
        if (size(arg_indices) > 4) then
            error_msg = 'date_and_time accepts at most four arguments'
            return
        end if
        actual = 0
        do i = 1, size(arg_indices)
            call unwrap_intrinsic_arg(arena, arg_indices(i), keyword, value_index)
            slot = i
            if (len_trim(keyword) > 0) then
                slot = findloc(names, lowercase_text(trim(keyword)), dim=1)
                if (slot == 0) then
                    error_msg = 'unknown date_and_time keyword: '//trim(keyword)
                    return
                end if
            end if
            if (actual(slot) /= 0) then
                error_msg = 'date_and_time argument supplied more than once'
                return
            end if
            actual(slot) = value_index
        end do
        if (.not. emit_void_call(context%session, '_ffc_dat_snapshot', no_args, &
                                 error_msg)) return
        do slot = 1, 3
            if (actual(slot) == 0) cycle
            if (.not. is_identifier(arena, actual(slot))) then
                error_msg = 'date_and_time '//trim(names(slot))// &
                            ' must be a character variable'
                return
            end if
            call get_identifier_name(arena, actual(slot), var_name, error_msg)
            if (len_trim(error_msg) > 0) return
            symbol_index = resolve_symbol_at_node(context, actual(slot), var_name)
            length = 0
            if (symbol_index > 0) then
                if (context%symbols(symbol_index)%value_kind == VALUE_CHARACTER &
                    .and. .not. context%symbols(symbol_index)%is_array) &
                    length = context%symbols(symbol_index)%character_length
            end if
            if (length <= 0) then
                error_msg = 'date_and_time '//trim(names(slot))// &
                            ' must be a fixed-length character variable'
                return
            end if
            if (.not. emit_alloca_bytes(context%session, &
                    i64_immediate(context%session, int(length + 1, c_int64_t)), &
                    address, error_msg)) return
            text_args(1) = i32_immediate(context%session, int(slot - 1, c_int64_t))
            text_args(2) = address
            text_args(3) = i64_immediate(context%session, int(length, c_int64_t))
            if (.not. emit_void_call(context%session, '_ffc_dat_text', &
                                     text_args, error_msg)) return
            context%symbols(symbol_index)%value = address
            context%symbols(symbol_index)%has_character_value = .true.
        end do
        if (actual(4) /= 0) then
            call default_integer_array_address(arena, actual(4), context, &
                'date_and_time values', address, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_void_call(context%session, '_ffc_dat_values', &
                                     [address], error_msg)) return
        end if
    end subroutine lower_date_and_time

    subroutine intrinsic_out_scalar(arena, arg_indices, context, name, kind, &
            symbol_index, error_msg, allow_f64)
        ! Resolve the single intent(out) scalar argument of a timing intrinsic
        ! and verify its declared kind.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_indices(:)
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        integer, intent(in) :: kind
        integer, intent(out) :: symbol_index
        character(len=:), allocatable, intent(out) :: error_msg
        logical, intent(in), optional :: allow_f64
        character(len=:), allocatable :: var_name
        logical :: accepts_f64

        symbol_index = 0
        accepts_f64 = .false.
        if (present(allow_f64)) accepts_f64 = allow_f64
        if (size(arg_indices) /= 1) then
            error_msg = trim(name)//' requires exactly one scalar argument'
            return
        end if
        if (.not. is_identifier(arena, arg_indices(1))) then
            error_msg = trim(name)//' argument must be a scalar variable'
            return
        end if
        call get_identifier_name(arena, arg_indices(1), var_name, error_msg)
        if (len_trim(error_msg) > 0) return
        symbol_index = find_symbol_compat(context, var_name)
        if (symbol_index <= 0) then
            error_msg = trim(name)//' argument is not declared: '//trim(var_name)
            return
        end if
        if (context%symbols(symbol_index)%value_kind /= kind .and. &
            (.not. accepts_f64 .or. &
             context%symbols(symbol_index)%value_kind /= VALUE_F64)) then
            error_msg = trim(name)//' argument has the wrong type: '//trim(var_name)
            return
        end if
        call set_empty(error_msg)
    end subroutine intrinsic_out_scalar

    subroutine store_intrinsic_scalar_result(context, symbol_index, value, &
            error_msg)
        ! Write a freshly computed scalar into its symbol, persisting through the
        ! backing address when the variable lives in memory.
        type(lowering_context_t), intent(inout) :: context
        integer, intent(in) :: symbol_index
        type(lr_operand_desc_t), intent(in) :: value
        character(len=:), allocatable, intent(out) :: error_msg

        context%symbols(symbol_index)%value = value
        if (context%symbols(symbol_index)%has_address) then
            call store_reference_value(context, symbol_index, value, error_msg)
            if (len_trim(error_msg) > 0) return
        end if
        call set_empty(error_msg)
    end subroutine store_intrinsic_scalar_result

    logical function emit_call_with_optional_padding(context, name, args, &
            error_msg) result(ok)
        ! Emit a void call to a contained subroutine, padding omitted trailing
        ! optional dummies with null pointers up to the callee's declared
        ! parameter count.
        type(lowering_context_t), intent(inout) :: context
        character(len=*), intent(in) :: name
        type(lr_operand_desc_t), intent(in) :: args(:)
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t), allocatable :: padded(:)
        type(lr_operand_desc_t) :: nullptr
        integer :: pcount
        integer :: j

        ok = .false.
        pcount = proc_param_count(context, name)
        ! A module procedure is not a nested procedure of this scope, so its
        ! dummy count only resolves through the arena. Without it an omitted
        ! trailing optional would be left unpadded and the callee would read an
        ! uninitialized parameter slot instead of a null reference.
        if (pcount < 0) pcount = arena_proc_param_count(context%arena, &
                                                       unmangled_proc_name(name))
        if (pcount <= size(args)) then
            ok = emit_void_call(context%session, name, args, error_msg)
            return
        end if

        nullptr%kind = LR_OP_KIND_IMM_I64
        nullptr%payload = 0_c_int64_t
        nullptr%typ = lr_type_ptr_s(context%session%handle)
        nullptr%global_offset = 0_c_int64_t
        allocate (padded(pcount))
        if (size(args) > 0) padded(1:size(args)) = args
        do j = size(args) + 1, pcount
            padded(j) = nullptr
        end do
        ok = emit_void_call(context%session, name, padded, error_msg)
    end function emit_call_with_optional_padding

    function unmangled_proc_name(name) result(source_name)
        ! Source name behind a module procedure's emitted symbol
        ! `__<module>_MOD_<name>`; any other name is returned unchanged.
        character(len=*), intent(in) :: name
        character(len=:), allocatable :: source_name
        integer :: marker

        source_name = trim(name)
        if (len(source_name) < 8) return
        if (source_name(1:2) /= '__') return
        marker = index(source_name, '_MOD_')
        if (marker <= 0) return
        source_name = source_name(marker + 5:)
    end function unmangled_proc_name
    recursive subroutine lower_i1_condition(arena, node_index, context, &
            value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: lhs
        type(lr_operand_desc_t) :: rhs
        integer(c_int) :: pred
        character(len=:), allocatable :: bin_op
        integer :: bin_left, bin_right, bin_line, bin_col
        integer :: compare_kind
        if (.not. node_exists(arena, node_index)) then
            error_msg = 'condition index does not reference an AST node'
            return
        end if
        if (bound_cached_kind(context, node_index) == VALUE_LOGICAL) then
            ! The current element of a mask operand inside an elemental loop.
            if (.not. bound_cached_element(context, node_index, VALUE_LOGICAL, &
                    lhs, error_msg)) return
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, lhs, &
                    i32_immediate(context%session, 0_c_int64_t), value, &
                    error_msg)) return
            return
        end if
        if (is_binary_op(arena, node_index)) then
            call get_binary_op_info(arena, node_index, bin_op, bin_left, &
                bin_right, bin_line, bin_col, error_msg)
            if (len_trim(error_msg) > 0) return
            if (trim(adjustl(lowercase_text(bin_op))) == '.not.') then
                ! Unary .not. is parsed as a binary op with a virtual operand;
                ! the real condition is the right operand. Invert it.
                call lower_i1_condition(arena, bin_right, context, lhs, &
                    error_msg)
                if (len_trim(error_msg) > 0) return
                rhs = lhs
                rhs%kind = LR_OP_KIND_IMM_I64
                rhs%payload = 0_c_int64_t
                if (.not. emit_liric_i32_icmp(context%session, LR_CMP_EQ, lhs, &
                    rhs, value, error_msg)) return
                call set_empty(error_msg)
                return
            end if
            block
                integer :: op_slot
                if (overloaded_operator_slot(arena, node_index, context, &
                                              op_slot)) then
                    if (operator_return_kind(context, op_slot) == &
                        VALUE_LOGICAL) then
                        call lower_overloaded_operator(arena, node_index, &
                                                       op_slot, context, lhs, &
                                                       error_msg)
                        if (len_trim(error_msg) > 0) return
                        rhs = i32_immediate(context%session, 0_c_int64_t)
                        if (.not. emit_liric_i32_icmp(context%session, &
                            LR_CMP_NE, lhs, rhs, value, error_msg)) return
                        return
                    end if
                end if
            end block
            if (is_logical_connective(bin_op)) then
                ! .and./.or./.eqv./.neqv. combine two i1 sub-conditions. Both
                ! operands are lowered (Fortran does not short-circuit), then
                ! combined with the matching bitwise op on the i1 values.
                call lower_logical_connective(arena, bin_op, bin_left, &
                    bin_right, context, value, error_msg)
                return
            end if
            call check_comparison_operand_types(arena, bin_op, bin_left, &
                bin_right, bin_line, bin_col, context, error_msg)
            if (len_trim(error_msg) > 0) return
            ! A comparison with a character operand lowers through Fortran's
            ! blank-padded lexical ordering.
            if (is_character_operand(arena, bin_left, context) .or. &
                is_character_operand(arena, bin_right, context)) then
                call lower_character_condition(arena, bin_op, bin_left, &
                    bin_right, context, value, error_msg)
                return
            end if
            ! A comparison whose operands are real (including libm intrinsic
            ! calls such as sin(x) > cos(y)) lowers through the float compare
            ! path at the widest operand kind (F2018 10.1.5.2.1), so comparing
            ! a real(8) against a default real literal compares in f64 rather
            ! than narrowing the wide operand.
            compare_kind = wider_real_kind( &
                scalar_real_expr_kind(arena, bin_left, context), &
                scalar_real_expr_kind(arena, bin_right, context))
            if (compare_kind == VALUE_F32) then
                ! An integer operand is promoted, as in the f64 branch below.
                call lower_f32_operand(arena, bin_left, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_f32_operand(arena, bin_right, context, rhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call real_compare_predicate(bin_op, pred, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_f32_fcmp(context%session, pred, lhs, rhs, &
                    value, error_msg)) return
                return
            end if
            if (compare_kind == VALUE_F64) then
                ! lower_f64_operand promotes an integer or f32 operand into the
                ! f64 comparison rather than narrowing the wide side.
                call lower_f64_operand(arena, bin_left, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_f64_operand(arena, bin_right, context, rhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call real_compare_predicate(bin_op, pred, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_f64_fcmp(context%session, pred, lhs, rhs, &
                    value, error_msg)) return
                return
            end if
            ! A comparison with a non-default-width integer operand
            ! (integer(1)/(2)/(8)) lowers each side through its matching
            ! iN path so the icmp compares same-width operands; emit_liric_i32_icmp
            ! is width-agnostic (the LIRIC IR infers width from the operands).
            if (is_i64_binary_op(arena, node_index, context)) then
                call lower_i64_expression(arena, bin_left, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_i64_expression(arena, bin_right, context, rhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call integer_compare_predicate(bin_op, pred, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_icmp(context%session, pred, lhs, rhs, &
                    value, error_msg)) return
                return
            end if
            if (is_i16_binary_op(arena, node_index, context)) then
                call lower_i16_expression(arena, bin_left, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_i16_expression(arena, bin_right, context, rhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call integer_compare_predicate(bin_op, pred, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_icmp(context%session, pred, lhs, rhs, &
                    value, error_msg)) return
                return
            end if
            if (is_i8_binary_op(arena, node_index, context)) then
                call lower_i8_expression(arena, bin_left, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call lower_i8_expression(arena, bin_right, context, rhs, error_msg)
                if (len_trim(error_msg) > 0) return
                call integer_compare_predicate(bin_op, pred, error_msg)
                if (len_trim(error_msg) > 0) return
                if (.not. emit_liric_i32_icmp(context%session, pred, lhs, rhs, &
                    value, error_msg)) return
                return
            end if
            call lower_i32_expression(arena, bin_left, context, lhs, error_msg)
            if (len_trim(error_msg) > 0) return
            call lower_i32_expression(arena, bin_right, context, rhs, error_msg)
            if (len_trim(error_msg) > 0) return
            call integer_compare_predicate(bin_op, pred, error_msg)
            if (len_trim(error_msg) > 0) return
            if (.not. emit_liric_i32_icmp(context%session, pred, lhs, rhs, &
                value, error_msg)) return
            return
        end if
        if (is_literal(arena, node_index)) then
            call lower_logical_expression(arena, node_index, context, lhs, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            rhs = i32_immediate(context%session, 0_c_int64_t)
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, lhs, &
                rhs, value, error_msg)) return
            return
        end if
        if (is_identifier(arena, node_index)) then
            call lower_logical_expression(arena, node_index, context, lhs, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            rhs = i32_immediate(context%session, 0_c_int64_t)
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, lhs, &
                rhs, value, error_msg)) return
            return
        end if
        select type (node => arena%entries(node_index)%node)
            type is (component_access_node)
            ! Scalar logical component used directly as a condition: x%flag.
            call lower_logical_expression(arena, node_index, context, lhs, &
                error_msg)
            if (len_trim(error_msg) > 0) return
            rhs = i32_immediate(context%session, 0_c_int64_t)
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, lhs, &
                rhs, value, error_msg)) return
            type is (call_or_subscript_node)
            if (node%base_expr_index > 0) then
                ! Logical array-component element used as a condition: x%flag(i).
                call lower_logical_expression(arena, node_index, context, lhs, &
                    error_msg)
                if (len_trim(error_msg) > 0) return
                rhs = i32_immediate(context%session, 0_c_int64_t)
                if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, lhs, &
                    rhs, value, error_msg)) return
            else if (is_present_call(arena, node_index)) then
                call lower_present_condition(arena, node_index, context, value, &
                    error_msg)
            else if ((node%is_array_access .and. &
                    array_access_value_kind(node, context) == VALUE_LOGICAL) &
                    .or. is_allocatable_element_ref(node, context)) then
                ! Logical array element used directly as a condition: flags(i).
                call lower_i32_array_element(arena, node, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                rhs = i32_immediate(context%session, 0_c_int64_t)
                if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, lhs, &
                    rhs, value, error_msg)) return
            else if (allocated(node%name)) then
                ! present() aside, every other named call (allocated(), the
                ! ISO_C_BINDING associated forms, and a contained logical
                ! function) shares lower_logical_call's dispatch.
                call lower_logical_call(arena, node, context, lhs, error_msg)
                if (len_trim(error_msg) > 0) return
                rhs = i32_immediate(context%session, 0_c_int64_t)
                if (.not. emit_liric_i32_icmp(context%session, LR_CMP_NE, lhs, &
                    rhs, value, error_msg)) return
            else
                error_msg = 'direct LIRIC session IF condition supports '// &
                    'comparisons, logicals, and present()'
            end if
        class default
            error_msg = 'direct LIRIC session IF requires an integer '// &
                'comparison or logical expression'
        end select
    end subroutine lower_i1_condition

    logical function is_logical_connective(op)
        character(len=*), intent(in) :: op
        select case (trim(adjustl(lowercase_text(op))))
        case ('.and.', 'and', '.or.', 'or', '.eqv.', 'eqv', '.neqv.', 'neqv', &
              '.xor.', 'xor')
            is_logical_connective = .true.
        case default
            is_logical_connective = .false.
        end select
    end function is_logical_connective

    subroutine lower_logical_connective(arena, op, left_index, right_index, &
            context, value, error_msg)
        type(ast_arena_t), intent(in) :: arena
        character(len=*), intent(in) :: op
        integer, intent(in) :: left_index, right_index
        type(lowering_context_t), intent(inout) :: context
        type(lr_operand_desc_t), intent(out) :: value
        character(len=:), allocatable, intent(out) :: error_msg
        type(lr_operand_desc_t) :: lhs, rhs
        type(lr_operand_desc_t) :: xor_value
        integer(c_int) :: opcode

        call lower_i1_condition(arena, left_index, context, lhs, error_msg)
        if (len_trim(error_msg) > 0) return
        call lower_i1_condition(arena, right_index, context, rhs, error_msg)
        if (len_trim(error_msg) > 0) return
        select case (trim(adjustl(lowercase_text(op))))
        case ('.and.', 'and')
            opcode = LR_OP_AND
        case ('.or.', 'or')
            opcode = LR_OP_OR
        case ('.neqv.', 'neqv')
            opcode = LR_OP_XOR
        case ('.xor.', 'xor')
            opcode = LR_OP_XOR
        case ('.eqv.', 'eqv')
            ! a .eqv. b is .not. (a .neqv. b): xor then invert the i1.
            if (.not. emit_i32_binary(context%session, LR_OP_XOR, lhs, rhs, &
                xor_value, error_msg)) return
            if (.not. emit_liric_i32_icmp(context%session, LR_CMP_EQ, xor_value, &
                i32_immediate(context%session, 0_c_int64_t), value, &
                error_msg)) return
            return
        case default
            error_msg = 'unsupported logical connective: '//trim(op)
            return
        end select
        if (.not. emit_i32_binary(context%session, opcode, lhs, rhs, value, &
            error_msg)) return
    end subroutine lower_logical_connective

    subroutine identifier_name(arena, node_index, name, error_msg)
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: node_index
        character(len=:), allocatable, intent(out) :: name
        character(len=:), allocatable, intent(out) :: error_msg
        if (.not. node_exists(arena, node_index)) then
            error_msg = 'identifier index does not reference an AST node'
            call set_empty(name)
            return
        end if
        if (is_identifier(arena, node_index)) then
            call get_identifier_name(arena, node_index, name, error_msg)
            return
        end if
        select type (node => arena%entries(node_index)%node)
            type is (call_or_subscript_node)
            if (allocated(node%arg_indices)) then
                error_msg = 'expected scalar assignment target'
                call set_empty(name)
                return
            end if
            name = node%name
            call set_empty(error_msg)
            type is (component_access_node)
            call unsupported_feature_error('derived type component assignment target', &
                node%line, node%column, &
                'direct LIRIC session does not '// &
                'support assigning to components', &
                error_msg)
            call set_empty(name)
        class default
            error_msg = 'expected identifier assignment target'
            call set_empty(name)
        end select
    end subroutine identifier_name
    subroutine grow_symbols(context)
        type(lowering_context_t), intent(inout) :: context
        type(symbol_t), allocatable :: tmp(:)
        integer :: old_size

        if (context%symbol_count < size(context%symbols)) return
        old_size = size(context%symbols)
        call move_alloc(context%symbols, tmp)
        allocate(context%symbols(2 * old_size))
        context%symbols(1:old_size) = tmp
    end subroutine grow_symbols

    subroutine grow_derived_types(context)
        type(lowering_context_t), intent(inout) :: context
        type(derived_type_info_t), allocatable :: tmp(:)
        integer :: old_size

        if (context%derived_type_count < size(context%derived_types)) return
        old_size = size(context%derived_types)
        call move_alloc(context%derived_types, tmp)
        allocate(context%derived_types(2 * old_size))
        context%derived_types(1:old_size) = tmp
    end subroutine grow_derived_types

    subroutine grow_module_exports(context)
        type(lowering_context_t), intent(inout) :: context
        type(module_exports_t), allocatable :: tmp(:)
        integer :: old_size

        if (context%module_export_count < size(context%module_exports)) return
        old_size = size(context%module_exports)
        call move_alloc(context%module_exports, tmp)
        allocate(context%module_exports(2 * old_size))
        context%module_exports(1:old_size) = tmp
    end subroutine grow_module_exports

    subroutine grow_function_names(context)
        type(lowering_context_t), intent(inout) :: context
        character(len=64), allocatable :: tmp_names(:)
        integer, allocatable :: tmp_kinds(:)
        integer, allocatable :: tmp_counts(:)
        integer, allocatable :: tmp_indices(:)
        integer :: old_size, new_size

        if (context%function_count < size(context%function_names)) return
        old_size = size(context%function_names)
        new_size = 2 * old_size
        call move_alloc(context%function_names, tmp_names)
        call move_alloc(context%function_value_kinds, tmp_kinds)
        call move_alloc(context%function_param_counts, tmp_counts)
        if (allocated(context%function_node_indices)) &
            call move_alloc(context%function_node_indices, tmp_indices)
        allocate(context%function_names(new_size))
        allocate(context%function_value_kinds(new_size))
        allocate(context%function_param_counts(new_size))
        allocate(context%function_node_indices(new_size))
        context%function_param_counts = 0
        context%function_node_indices = 0
        context%function_names(1:old_size) = tmp_names
        context%function_value_kinds(1:old_size) = tmp_kinds
        context%function_param_counts(1:old_size) = tmp_counts
        if (allocated(tmp_indices)) &
            context%function_node_indices(1:size(tmp_indices)) = tmp_indices
    end subroutine grow_function_names

    integer function find_symbol_compat(context, name) result(index)
        !! Compatibility lookup for symbols synthesized without a FortFront
        !! declaration (for example inferred locals, DO variables, and ABI
        !! temporaries). Reference sites with an AST node must use
        !! resolve_symbol_at_node so declaration identity is consulted first.
        !! Keep this adapter private while the remaining synthetic-symbol
        !! paths migrate away from textual lookup (#332).
        type(lowering_context_t), intent(in) :: context
        character(len=*), intent(in) :: name
        integer :: i
        index = 0
        ! Search newest-first so a BLOCK-local declaration shadows an
        ! identically named outer symbol (variable_usage_shadowed_block). Names
        ! are unique outside nested scopes, so this matches forward search there.
        do i = context%symbol_count, 1, -1
            ! Fortran identifiers are case-insensitive. FortFront lowercases
            ! declared names but can preserve the source case at use sites, so a
            ! case-folded comparison is required to match them.
            if (same_name(trim(context%symbols(i)%name), trim(name))) then
                index = i
                return
            end if
        end do
    end function find_symbol_compat

    integer function find_symbol_same_scope(context, name) result(index)
        ! Like find_symbol_compat, but ignores symbols belonging to an enclosing
        ! scope (index <= block_scope_floor). A declaration that re-uses a name
        ! from an outer BLOCK scope is a legal shadow, not a duplicate (#280).
        type(lowering_context_t), intent(in) :: context
        character(len=*), intent(in) :: name
        index = find_symbol_compat(context, name)
        if (index > 0 .and. index <= context%block_scope_floor) index = 0
    end function find_symbol_same_scope

    integer function resolve_symbol_at_node(context, node_index, name) &
            result(index)
        !! Resolve a name reference to a lowering symbol (#327).
        !!
        !! FortFront owns name resolution: it maps the reference to a
        !! declaration binding, and the binding table maps that identity to a
        !! symbol slot. Local bindings must resolve to an exact symbol identity.
        !! Host- and USE-associated symbols may additionally use the private
        !! compatibility adapter because module and .fmod import paths can
        !! materialize legacy storage without carrying the local binding table
        !! entry. The same exception covers inferred lazy-Fortran symbols that
        !! have no collected declaration record. Collected direct/local
        !! bindings never fall through to a flat name scan (#332).
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: node_index
        character(len=*), intent(in) :: name
        type(declaration_binding_t) :: binding
        character(len=:), allocatable :: resolve_error
        integer :: bound, compat

        index = 0
        if (node_index <= 0) then
            index = find_symbol_compat(context, name)
            return
        end if
        call resolve_name_at_node(context%arena, node_index, name, binding, &
            resolve_error)
        if (len_trim(resolve_error) == 0 .and. binding%found) then
            bound = find_symbol_for_binding(context, binding)
            if (symbol_slot_holds_binding(context, bound, binding)) then
                index = bound
                return
            end if
            compat = find_symbol_compat(context, name)
            if (compat > 0) then
                if (context%symbols(compat)%is_statement_function_argument) then
                    index = compat
                    return
                end if
            end if
            if (binding%association /= ASSOCIATION_HOST .and. &
                binding%association /= ASSOCIATION_USE .and. &
                find_declaration_record(context, binding) > 0) return
        end if
        if (len_trim(resolve_error) > 0) return
        index = find_symbol_compat(context, name)
    end function resolve_symbol_at_node

    integer function find_symbol_for_binding(context, binding) result(index)
        !! Find a symbol by FortFront identity, without consulting its spelling.
        type(lowering_context_t), intent(in) :: context
        type(declaration_binding_t), intent(in) :: binding
        integer :: i

        index = context%binding_table%find_binding( &
            binding%declaration_node_index, binding%declaration_entity_index, &
            binding%scope_node_index)
        if (symbol_slot_holds_binding(context, index, binding)) return
        index = 0
        do i = context%symbol_count, 1, -1
            if (.not. context%symbols(i)%has_binding) cycle
            if (context%symbols(i)%binding_declaration_index /= &
                binding%declaration_node_index) cycle
            if (context%symbols(i)%binding_entity_index /= &
                binding%declaration_entity_index) cycle
            if (context%symbols(i)%binding_scope_index /= &
                binding%scope_node_index) cycle
            index = i
            return
        end do
    end function find_symbol_for_binding

    logical function symbol_slot_holds_binding(context, slot, binding) &
            result(holds)
        !! True when `slot` is a live symbol that still carries this exact
        !! binding identity. The lowering context reuses slot numbers once a
        !! BLOCK or a procedure body pops its locals, so the identity stored
        !! on the symbol itself — not the table entry — is the authority.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: slot
        type(declaration_binding_t), intent(in) :: binding

        holds = .false.
        if (slot <= 0) return
        if (slot > context%symbol_count) return
        if (.not. context%symbols(slot)%has_binding) return
        if (context%symbols(slot)%binding_declaration_index /= &
            binding%declaration_node_index) return
        if (context%symbols(slot)%binding_entity_index /= &
            binding%declaration_entity_index) return
        if (context%symbols(slot)%binding_scope_index /= &
            binding%scope_node_index) return
        holds = .true.
    end function symbol_slot_holds_binding

    subroutine fold_named_constant_at_node(context, node_index, name, value, &
            found, error_msg)
        !! A named constant that FortFront resolves at this reference but that
        !! has no lowering symbol — a host-associated PARAMETER, whose
        !! declaration was lowered into a different context. Its value comes
        !! from the bound declaration's own initializer, reached through the
        !! binding rather than by searching the arena for the spelling: an
        !! identically named constant in a module that is not USEd stays
        !! invisible and keeps producing the undeclared-name diagnostic.
        type(lowering_context_t), intent(in) :: context
        integer, intent(in) :: node_index
        character(len=*), intent(in) :: name
        integer(c_int64_t), intent(out) :: value
        logical, intent(out) :: found
        character(len=:), allocatable, intent(out) :: error_msg
        type(declaration_binding_t) :: binding
        character(len=:), allocatable :: resolve_error
        character(len=:), allocatable :: fold_error

        value = 0_c_int64_t
        found = .false.
        call set_empty(error_msg)
        if (node_index <= 0) return
        call resolve_name_at_node(context%arena, node_index, name, binding, &
            resolve_error)
        if (len_trim(resolve_error) > 0) return
        if (.not. binding%found) return
        if (binding%binding_kind /= BINDING_NAMED_CONSTANT) return
        call fold_i32_binding(context%arena, context, binding, value, fold_error)
        if (len_trim(fold_error) > 0) return
        found = .true.
    end subroutine fold_named_constant_at_node

    subroutine unwrap_intrinsic_arg(arena, arg_index, keyword, value_index)
        !! FortFront represents intrinsic keyword actuals as assignments.
        type(ast_arena_t), intent(in) :: arena
        integer, intent(in) :: arg_index
        character(len=:), allocatable, intent(out) :: keyword
        integer, intent(out) :: value_index
        character(len=:), allocatable :: id_name, id_error

        keyword = ''
        value_index = arg_index
        if (.not. node_exists(arena, arg_index)) return
        select type (arg => arena%entries(arg_index)%node)
        type is (assignment_node)
            if (arg%value_index > 0) value_index = arg%value_index
            if (.not. node_exists(arena, arg%target_index)) return
            if (.not. is_identifier(arena, arg%target_index)) return
            call get_identifier_name(arena, arg%target_index, id_name, id_error)
            if (len_trim(id_error) > 0) return
            keyword = lowercase_text(trim(id_name))
        end select
    end subroutine unwrap_intrinsic_arg

    subroutine intrinsic_real_conversion_args(arena, node, value_index, kind_index)
        !! Locate the value and KIND actuals, including reordered keywords.
        type(ast_arena_t), intent(in) :: arena
        type(call_or_subscript_node), intent(in) :: node
        integer, intent(out) :: value_index
        integer, intent(out) :: kind_index
        character(len=:), allocatable :: keyword
        integer :: i, actual_index, positional_count

        value_index = 0
        kind_index = 0
        positional_count = 0
        if (.not. allocated(node%arg_indices)) return
        do i = 1, size(node%arg_indices)
            call unwrap_intrinsic_arg(arena, node%arg_indices(i), keyword, &
                                       actual_index)
            if (same_name(keyword, 'kind')) then
                kind_index = actual_index
            else if (len_trim(keyword) == 0) then
                positional_count = positional_count + 1
                if (positional_count == 1) then
                    value_index = actual_index
                else if (positional_count == 2) then
                    kind_index = actual_index
                end if
            else if (same_name(keyword, 'a') .and. value_index == 0) then
                value_index = actual_index
            end if
        end do
    end subroutine intrinsic_real_conversion_args

    logical function same_name(lhs, rhs)
        character(len=*), intent(in) :: lhs
        character(len=*), intent(in) :: rhs

        same_name = lowercase_text(lhs) == lowercase_text(rhs)
    end function same_name

    function lowercase_text(text) result(lowered)
        character(len=*), intent(in) :: text
        character(len=len_trim(text)) :: lowered
        integer :: code
        integer :: i

        do i = 1, len(lowered)
            code = iachar(text(i:i))
            if (code >= iachar('A') .and. code <= iachar('Z')) then
                lowered(i:i) = achar(code + 32)
            else
                lowered(i:i) = text(i:i)
            end if
        end do
    end function lowercase_text

end module session_program_lowering_impl
