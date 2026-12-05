module ffc_suite_group_11
    use ffc_case_test_session_open_close_file_compiler, only: &
        case_test_session_open_close_file_compiler
    use ffc_case_test_session_open_file_variable_compiler, only: &
        case_test_session_open_file_variable_compiler
    use ffc_case_test_session_open_positional_unit_compiler, only: &
        case_test_session_open_positional_unit_compiler
    use ffc_case_test_session_open_status_variable_compiler, only: &
        case_test_session_open_status_variable_compiler
    use ffc_case_test_session_operator_overload_compiler, only: &
        case_test_session_operator_overload_compiler
    use ffc_case_test_session_optional_args_compiler, only: &
        case_test_session_optional_args_compiler
    use ffc_case_test_session_optional_scalar_kinds_compiler, only: &
        case_test_session_optional_scalar_kinds_compiler
    use ffc_case_test_session_pack_unpack_compiler, only: &
        case_test_session_pack_unpack_compiler
    use ffc_case_test_session_pause_compiler, only: &
        case_test_session_pause_compiler
    use ffc_case_test_session_pdt_constant_compiler, only: &
        case_test_session_pdt_constant_compiler
    use ffc_case_test_session_pdt_inheritance_compiler, only: &
        case_test_session_pdt_inheritance_compiler
    use ffc_case_test_session_plain_derived_value_compiler, only: &
        case_test_session_plain_derived_value_compiler
    use ffc_case_test_session_pointer_array_compiler, only: &
        case_test_session_pointer_array_compiler
    use ffc_case_test_session_pointer_array_descriptor_compiler, only: &
        case_test_session_pointer_array_descriptor_compiler
    use ffc_case_test_session_pointer_array_rank2_compiler, only: &
        case_test_session_pointer_array_rank2_compiler
    use ffc_case_test_session_pointer_associated2_compiler, only: &
        case_test_session_pointer_associated2_compiler
    use ffc_case_6060197a4bcf6129f05a0604, only: &
        case_test_session_pointer_derived_component_rank234_compiler
    use ffc_case_test_session_pointer_descriptor_compiler, only: &
        case_test_session_pointer_descriptor_compiler
    use ffc_case_test_session_pointer_function_result_compiler, only: &
        case_test_session_pointer_function_result_compiler
    use ffc_case_test_session_pointer_intent_in_target_arg_compiler, only: &
        case_test_session_pointer_intent_in_target_arg_compiler
    use ffc_case_test_session_pointer_proc_compiler, only: &
        case_test_session_pointer_proc_compiler
    use ffc_case_test_session_pointer_scalar_compiler, only: &
        case_test_session_pointer_scalar_compiler
    use ffc_case_test_session_pointer_scalar_kinds_compiler, only: &
        case_test_session_pointer_scalar_kinds_compiler
    use ffc_case_test_session_pointer_section_rank4_compiler, only: &
        case_test_session_pointer_section_rank4_compiler
    use ffc_case_test_session_polymorphic_allocatable_array_compiler, only: &
        case_test_session_polymorphic_allocatable_array_compiler
    use ffc_case_test_session_polymorphic_array_compiler, only: &
        case_test_session_polymorphic_array_compiler
    use ffc_case_test_session_print_runtime_compiler, only: &
        case_test_session_print_runtime_compiler
    use ffc_case_5c140e4c93b8d4c194246fb3, only: &
        case_test_session_proc_pointer_component_associated_compiler
    use ffc_case_test_session_proc_pointer_init_compiler, only: &
        case_test_session_proc_pointer_init_compiler
    use ffc_case_test_session_proc_pointer_type_interface_compiler, only: &
        case_test_session_proc_pointer_type_interface_compiler
    use ffc_case_test_session_proc_ptr_scalar_f32_compiler, only: &
        case_test_session_proc_ptr_scalar_f32_compiler
    use ffc_case_test_session_proc_ptr_scalar_f64_compiler, only: &
        case_test_session_proc_ptr_scalar_f64_compiler
    use ffc_case_test_session_procedure_dummy_argument_compiler, only: &
        case_test_session_procedure_dummy_argument_compiler
    use ffc_case_test_session_program_units_compiler, only: &
        case_test_session_program_units_compiler
    implicit none
    private
    public :: run_group
contains
    subroutine run_group(name, matched)
        character(len=*), intent(in) :: name
        logical, intent(out) :: matched

        matched = .true.
        select case (name)
        case ("test_session_open_close_file_compiler")
            call case_test_session_open_close_file_compiler()
        case ("test_session_open_file_variable_compiler")
            call case_test_session_open_file_variable_compiler()
        case ("test_session_open_positional_unit_compiler")
            call case_test_session_open_positional_unit_compiler()
        case ("test_session_open_status_variable_compiler")
            call case_test_session_open_status_variable_compiler()
        case ("test_session_operator_overload_compiler")
            call case_test_session_operator_overload_compiler()
        case ("test_session_optional_args_compiler")
            call case_test_session_optional_args_compiler()
        case ("test_session_optional_scalar_kinds_compiler")
            call case_test_session_optional_scalar_kinds_compiler()
        case ("test_session_pack_unpack_compiler")
            call case_test_session_pack_unpack_compiler()
        case ("test_session_pause_compiler")
            call case_test_session_pause_compiler()
        case ("test_session_pdt_constant_compiler")
            call case_test_session_pdt_constant_compiler()
        case ("test_session_pdt_inheritance_compiler")
            call case_test_session_pdt_inheritance_compiler()
        case ("test_session_plain_derived_value_compiler")
            call case_test_session_plain_derived_value_compiler()
        case ("test_session_pointer_array_compiler")
            call case_test_session_pointer_array_compiler()
        case ("test_session_pointer_array_descriptor_compiler")
            call case_test_session_pointer_array_descriptor_compiler()
        case ("test_session_pointer_array_rank2_compiler")
            call case_test_session_pointer_array_rank2_compiler()
        case ("test_session_pointer_associated2_compiler")
            call case_test_session_pointer_associated2_compiler()
        case ("test_session_pointer_derived_component_rank234_compiler")
            call case_test_session_pointer_derived_component_rank234_compiler()
        case ("test_session_pointer_descriptor_compiler")
            call case_test_session_pointer_descriptor_compiler()
        case ("test_session_pointer_function_result_compiler")
            call case_test_session_pointer_function_result_compiler()
        case ("test_session_pointer_intent_in_target_arg_compiler")
            call case_test_session_pointer_intent_in_target_arg_compiler()
        case ("test_session_pointer_proc_compiler")
            call case_test_session_pointer_proc_compiler()
        case ("test_session_pointer_scalar_compiler")
            call case_test_session_pointer_scalar_compiler()
        case ("test_session_pointer_scalar_kinds_compiler")
            call case_test_session_pointer_scalar_kinds_compiler()
        case ("test_session_pointer_section_rank4_compiler")
            call case_test_session_pointer_section_rank4_compiler()
        case ("test_session_polymorphic_allocatable_array_compiler")
            call case_test_session_polymorphic_allocatable_array_compiler()
        case ("test_session_polymorphic_array_compiler")
            call case_test_session_polymorphic_array_compiler()
        case ("test_session_print_runtime_compiler")
            call case_test_session_print_runtime_compiler()
        case ("test_session_proc_pointer_component_associated_compiler")
            call case_test_session_proc_pointer_component_associated_compiler()
        case ("test_session_proc_pointer_init_compiler")
            call case_test_session_proc_pointer_init_compiler()
        case ("test_session_proc_pointer_type_interface_compiler")
            call case_test_session_proc_pointer_type_interface_compiler()
        case ("test_session_proc_ptr_scalar_f32_compiler")
            call case_test_session_proc_ptr_scalar_f32_compiler()
        case ("test_session_proc_ptr_scalar_f64_compiler")
            call case_test_session_proc_ptr_scalar_f64_compiler()
        case ("test_session_procedure_dummy_argument_compiler")
            call case_test_session_procedure_dummy_argument_compiler()
        case ("test_session_program_units_compiler")
            call case_test_session_program_units_compiler()
        case default
            matched = .false.
        end select
    end subroutine run_group
end module ffc_suite_group_11
