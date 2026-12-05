module ffc_suite_group_06
    use ffc_case_test_session_derived_element_rank234_compiler, only: &
        case_test_session_derived_element_rank234_compiler
    use ffc_case_test_session_derived_empty_type_compiler, only: &
        case_test_session_derived_empty_type_compiler
    use ffc_case_test_session_derived_nested_array_component_compiler, only: &
        case_test_session_derived_nested_array_component_compiler
    use ffc_case_test_session_derived_pointer_component_compiler, only: &
        case_test_session_derived_pointer_component_compiler
    use ffc_case_test_session_derived_real_component_compiler, only: &
        case_test_session_derived_real_component_compiler
    use ffc_case_test_session_derived_scalar_initializer_compiler, only: &
        case_test_session_derived_scalar_initializer_compiler
    use ffc_case_test_session_derived_section_assumed_shape_compiler, only: &
        case_test_session_derived_section_assumed_shape_compiler
    use ffc_case_test_session_derived_type_compiler, only: &
        case_test_session_derived_type_compiler
    use ffc_case_test_session_derived_typed_defaults_compiler, only: &
        case_test_session_derived_typed_defaults_compiler
    use ffc_case_test_session_dim_numeric_mask_compiler, only: &
        case_test_session_dim_numeric_mask_compiler
    use ffc_case_test_session_dim_reduction_compiler, only: &
        case_test_session_dim_reduction_compiler
    use ffc_case_test_session_dimension_statement_compiler, only: &
        case_test_session_dimension_statement_compiler
    use ffc_case_test_session_do_while_compiler, only: &
        case_test_session_do_while_compiler
    use ffc_case_test_session_do_while_conditional_stop_compiler, only: &
        case_test_session_do_while_conditional_stop_compiler
    use ffc_case_test_session_do_while_gfortran_compiler, only: &
        case_test_session_do_while_gfortran_compiler
    use ffc_case_test_session_dogfood_select_type_compiler, only: &
        case_test_session_dogfood_select_type_compiler
    use ffc_case_test_session_dotted_operators_compiler, only: &
        case_test_session_dotted_operators_compiler
    use ffc_case_test_session_dummy_array_bound_call_site_compiler, only: &
        case_test_session_dummy_array_bound_call_site_compiler
    use ffc_case_test_session_e_descriptor_compiler, only: &
        case_test_session_e_descriptor_compiler
    use ffc_case_test_session_elemental_class_compiler, only: &
        case_test_session_elemental_class_compiler
    use ffc_case_test_session_elemental_operands_compiler, only: &
        case_test_session_elemental_operands_compiler
    use ffc_case_test_session_elemental_procedure_compiler, only: &
        case_test_session_elemental_procedure_compiler
    use ffc_case_test_session_elseif_chain_compiler, only: &
        case_test_session_elseif_chain_compiler
    use ffc_case_test_session_emit_fmod_compiler, only: &
        case_test_session_emit_fmod_compiler
    use ffc_case_test_session_empty_derived_type_581_compiler, only: &
        case_test_session_empty_derived_type_581_compiler
    use ffc_case_test_session_empty_print_compiler, only: &
        case_test_session_empty_print_compiler
    use ffc_case_test_session_empty_program_compiler, only: &
        case_test_session_empty_program_compiler
    use ffc_case_test_session_empty_program_object_compiler, only: &
        case_test_session_empty_program_object_compiler
    use ffc_case_test_session_enum_compiler, only: &
        case_test_session_enum_compiler
    use ffc_case_test_session_equivalence_compiler, only: &
        case_test_session_equivalence_compiler
    use ffc_case_test_session_external_dummy_callback_compiler, only: &
        case_test_session_external_dummy_callback_compiler
    use ffc_case_test_session_external_interface_procedure_compiler, only: &
        case_test_session_external_interface_procedure_compiler
    implicit none
    private
    public :: run_group
contains
    subroutine run_group(name, matched)
        character(len=*), intent(in) :: name
        logical, intent(out) :: matched

        matched = .true.
        select case (name)
        case ("test_session_derived_element_rank234_compiler")
            call case_test_session_derived_element_rank234_compiler()
        case ("test_session_derived_empty_type_compiler")
            call case_test_session_derived_empty_type_compiler()
        case ("test_session_derived_nested_array_component_compiler")
            call case_test_session_derived_nested_array_component_compiler()
        case ("test_session_derived_pointer_component_compiler")
            call case_test_session_derived_pointer_component_compiler()
        case ("test_session_derived_real_component_compiler")
            call case_test_session_derived_real_component_compiler()
        case ("test_session_derived_scalar_initializer_compiler")
            call case_test_session_derived_scalar_initializer_compiler()
        case ("test_session_derived_section_assumed_shape_compiler")
            call case_test_session_derived_section_assumed_shape_compiler()
        case ("test_session_derived_type_compiler")
            call case_test_session_derived_type_compiler()
        case ("test_session_derived_typed_defaults_compiler")
            call case_test_session_derived_typed_defaults_compiler()
        case ("test_session_dim_numeric_mask_compiler")
            call case_test_session_dim_numeric_mask_compiler()
        case ("test_session_dim_reduction_compiler")
            call case_test_session_dim_reduction_compiler()
        case ("test_session_dimension_statement_compiler")
            call case_test_session_dimension_statement_compiler()
        case ("test_session_do_while_compiler")
            call case_test_session_do_while_compiler()
        case ("test_session_do_while_conditional_stop_compiler")
            call case_test_session_do_while_conditional_stop_compiler()
        case ("test_session_do_while_gfortran_compiler")
            call case_test_session_do_while_gfortran_compiler()
        case ("test_session_dogfood_select_type_compiler")
            call case_test_session_dogfood_select_type_compiler()
        case ("test_session_dotted_operators_compiler")
            call case_test_session_dotted_operators_compiler()
        case ("test_session_dummy_array_bound_call_site_compiler")
            call case_test_session_dummy_array_bound_call_site_compiler()
        case ("test_session_e_descriptor_compiler")
            call case_test_session_e_descriptor_compiler()
        case ("test_session_elemental_class_compiler")
            call case_test_session_elemental_class_compiler()
        case ("test_session_elemental_operands_compiler")
            call case_test_session_elemental_operands_compiler()
        case ("test_session_elemental_procedure_compiler")
            call case_test_session_elemental_procedure_compiler()
        case ("test_session_elseif_chain_compiler")
            call case_test_session_elseif_chain_compiler()
        case ("test_session_emit_fmod_compiler")
            call case_test_session_emit_fmod_compiler()
        case ("test_session_empty_derived_type_581_compiler")
            call case_test_session_empty_derived_type_581_compiler()
        case ("test_session_empty_print_compiler")
            call case_test_session_empty_print_compiler()
        case ("test_session_empty_program_compiler")
            call case_test_session_empty_program_compiler()
        case ("test_session_empty_program_object_compiler")
            call case_test_session_empty_program_object_compiler()
        case ("test_session_enum_compiler")
            call case_test_session_enum_compiler()
        case ("test_session_equivalence_compiler")
            call case_test_session_equivalence_compiler()
        case ("test_session_external_dummy_callback_compiler")
            call case_test_session_external_dummy_callback_compiler()
        case ("test_session_external_interface_procedure_compiler")
            call case_test_session_external_interface_procedure_compiler()
        case default
            matched = .false.
        end select
    end subroutine run_group
end module ffc_suite_group_06
